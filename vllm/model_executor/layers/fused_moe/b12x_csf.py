# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""b12x experts for NVFP4 checkpoints whose block scales stay CSF-compressed.

Targets the b12x preparation API shipped in FlashInfer
(``flashinfer/experimental/b12x``, imported as ``b12x``): prepared experts,
``plan_execution`` capacity plans, ``bind``/``run`` and ``expand_scales``.
Adapted from local-inference-lab/vllm integration/karmic-kraken-beta
(``vllm/model_executor/layers/fused_moe/b12x.py`` @ 13b13ad54b), without its
preparation-provider plumbing: each layer prepares its plan at load time.
"""

import weakref
from functools import partial
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.config import get_current_vllm_config_or_none
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import QuantKey

logger = init_logger(__name__)


def _fused_moe() -> Any:
    from b12x.moe import fused_moe

    return fused_moe


def _is_current_stream_capturing() -> bool:
    is_capturing = getattr(torch.cuda, "is_current_stream_capturing", None)
    return bool(is_capturing is not None and is_capturing())


def _planned_token_counts(max_tokens: int) -> tuple[int, ...]:
    config = get_current_vllm_config_or_none()
    sizes: list[int] = []
    if config is not None:
        sizes = list(config.compilation_config.cudagraph_capture_sizes or [])
    return tuple(sorted({int(s) for s in sizes if 0 < int(s) <= max_tokens}))


def _max_tokens() -> int:
    config = get_current_vllm_config_or_none()
    if config is None:
        return 8192
    return int(config.scheduler_config.max_num_batched_tokens)


def _prepare_call_factory(*, tokens: int, topk: int, prepared: Any):
    """Priming tensors for one planned token count (trial-only bindings)."""
    shared: tuple[weakref.ref, ...] | None = None

    def factory(state: Any):
        from b12x.moe.fused_moe.workloads import make_tuning_routes
        from b12x.preparation import PreparedCall

        nonlocal shared
        tensors = None if shared is None else tuple(ref() for ref in shared)
        if tensors is None or any(t is None for t in tensors):
            device = prepared.device
            hidden = torch.empty(
                (tokens, int(prepared.hidden_size)),
                dtype=prepared.plan.activation.io_dtype,
                device=device,
            )
            generator = torch.Generator(device=device).manual_seed(42)
            source = torch.empty_like(hidden).normal_(
                mean=0.0, std=0.125, generator=generator
            )
            output = torch.empty_like(hidden)
            route_ids = make_tuning_routes(
                tokens, topk, int(prepared.num_experts), device=device
            )
            logits = (
                torch.arange(tokens, dtype=torch.float32, device=device)[:, None]
                * 0.03125
                + torch.arange(topk, dtype=torch.float32, device=device)[None, :]
                * 0.125
            )
            route_weights = torch.softmax(logits, dim=-1).contiguous()
            ids = torch.empty_like(route_ids[0])
            weights = torch.empty_like(route_weights)
            tensors = (hidden, source, output, route_ids, route_weights, ids, weights)
            shared = tuple(weakref.ref(t) for t in tensors)
        assert tensors is not None
        hidden, source, output, route_ids, route_weights, ids, weights = (
            t for t in tensors if t is not None
        )
        scratch = tuple(
            torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
            for spec in state.scratch.scratch_specs()
        )

        def reset() -> None:
            output.zero_()
            for buffer in scratch:
                buffer.zero_()

        def produce(pattern: int = 0) -> None:
            hidden.copy_(source)
            ids.copy_(route_ids[pattern])
            weights.copy_(route_weights)

        def restore() -> None:
            reset()
            produce()

        binding = state.bind(
            scratch=scratch,
            a=hidden,
            experts=prepared,
            topk_weights=weights,
            topk_ids=ids,
            output=output,
            input_scales_static=True,
        )
        return PreparedCall(
            run=binding.run,
            output=output,
            produce=produce,
            reset=reset,
            restore=restore,
            capture_safe=False,
            benchmark_producers=tuple(
                partial(produce, p) for p in range(route_ids.shape[0])
            ),
        )

    return factory


class B12xCsfExperts(mk.FusedMoEExpertsModular):
    """TP-only b12x experts over prepared (optionally CSF-scale) NVFP4 weights."""

    # Set by the NVFP4-CSF method while the shared scale scratch already holds
    # this layer's expanded scales.
    scales_expanded = False
    _a4_prefill_enabled = False

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ) -> None:
        super().__init__(moe_config=moe_config, quant_config=quant_config)
        self._prepared_experts: Any = None
        self._plan: Any = None
        self._apply_router_weight_on_input = False

    def install_prepared_experts(self, layer: torch.nn.Module, prepared: Any) -> None:
        """Adopt prepared experts and prepare this layer's execution plan."""
        from b12x.preparation import prepare_default

        fused_moe = _fused_moe()
        if not isinstance(prepared, fused_moe.PreparedExperts):
            raise TypeError("b12x CSF experts require fused_moe.PreparedExperts")
        self._prepared_experts = prepared
        self._apply_router_weight_on_input = bool(
            getattr(layer, "apply_router_weight_on_input", False)
        )
        topk = int(self.moe_config.experts_per_token)
        max_tokens = _max_tokens()
        counts = _planned_token_counts(max_tokens)
        plan = fused_moe.plan_execution(
            experts=prepared,
            capacity=fused_moe.ExecutionCapacity(
                max_tokens=max_tokens,
                top_k=topk,
                warmup_token_counts=counts,
                route_num_experts=0,
            ),
            routing=fused_moe.RoutingSpec(
                apply_router_weight_on_input=self._apply_router_weight_on_input
            ),
        )
        name = f"fused_moe:{getattr(layer, 'layer_name', id(layer))}"
        if hasattr(plan, "token_counts"):
            request = plan.request(
                name=name,
                prepare_calls={
                    n: _prepare_call_factory(tokens=n, topk=topk, prepared=prepared)
                    for n in plan.token_counts
                },
            )
        else:
            request = plan.request(
                name=name,
                prepare_call=_prepare_call_factory(
                    tokens=max(counts) if counts else 1, topk=topk, prepared=prepared
                ),
            )
        prepare_default(request)
        self._plan = plan

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_current_device() -> bool:
        from vllm.platforms import current_platform

        return (
            current_platform.is_cuda()
            and current_platform.is_device_capability_family(120)
        )

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return False

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation == MoEActivation.SILU

    @staticmethod
    def _supports_parallel_config(
        moe_parallel_config: FusedMoEParallelConfig,
    ) -> bool:
        return (
            not moe_parallel_config.use_ep
            and moe_parallel_config.ep_size == 1
            and moe_parallel_config.dp_size == 1
            and not moe_parallel_config.use_all2all_kernels
            and not moe_parallel_config.enable_eplb
        )

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    def supports_expert_map(self) -> bool:
        return False

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _prepared(self) -> Any:
        if self._prepared_experts is None or self._plan is None:
            raise RuntimeError("b12x CSF experts were not prepared")
        return self._prepared_experts

    def moe_problem_size(
        self,
        a1: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> tuple[int, int, int, int, int]:
        prepared = self._prepared()
        tokens = int(a1.shape[0] if a1.ndim == 2 else a1.shape[1])
        return (
            int(prepared.num_experts),
            tokens,
            int(prepared.intermediate_size) * 2,
            int(a1.shape[-1]),
            int(topk_ids.shape[1]),
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        self._prepared()
        required = sum(spec.nbytes for spec in self._plan.scratch_specs())
        itemsize = self.moe_config.in_dtype.itemsize
        return (0,), (max(1, (required + itemsize - 1) // itemsize),), (M, K)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor | None,
        workspace2: torch.Tensor | None,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool | None,
    ) -> None:
        if expert_map is not None:
            raise ValueError("b12x TP MoE does not support expert maps")
        prepared = self._prepared()
        if topk_ids.dtype not in (torch.int32, torch.int64) or not (
            topk_ids.is_contiguous()
        ):
            raise TypeError("b12x MoE topk_ids must be contiguous int32 or int64")
        if topk_weights.dtype != torch.float32 or not topk_weights.is_contiguous():
            topk_weights = topk_weights.to(torch.float32).contiguous()
        if workspace2 is None or not workspace2.is_contiguous():
            raise ValueError("b12x MoE requires contiguous caller-owned workspace2")
        scratch = workspace2.view(-1).view(torch.uint8)
        expanded = {"scales_expanded": True} if self.scales_expanded else {}
        fused_moe = _fused_moe()
        binding = fused_moe.bind(
            self._plan,
            scratch=scratch,
            a=hidden_states,
            experts=prepared,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            output=output,
            input_scales_static=True,
            **expanded,
        )
        fused_moe.run(binding=binding)

    def moe_sum(self, input: torch.Tensor, output: torch.Tensor) -> None:
        raise NotImplementedError("LoRA is not supported for B12xCsfExperts")
