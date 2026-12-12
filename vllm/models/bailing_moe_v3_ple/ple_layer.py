# SPDX-License-Identifier: Apache-2.0
"""Plain-torch Ling PLE layer: n-gram gather, gate, depthwise short conv.

The four hyper-connection streams of the shell checkpoint are collapsed to a
single 2560-wide stream by averaging each 2560-row block, so the layer is a
single-stream residual graft.  The conv history lives in the paged mamba state
cache the runner binds to every registered MambaBase layer, so decode,
chunked prefill and speculative verification share one kernel.  The host
resolves table rows in model-state prepare_inputs; the compiled forward only
reads device tensors and never branches on a tensor value.

Math follows vllm/models/qwen4_exp/common/ops/ple.py::_ple_gate_kernel and the
short conv it feeds, including the dtype rounding of every intermediate:

    gated  = (gate * value).to(dtype)
    normed = rms(gated) * (1 + norm_conv)          # float32
    out    = gated + silu(conv(normed))            # conv accumulated in f32
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import torch
from torch import nn

from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    is_conv_state_dim_first,
)
from vllm.v1.attention.backends.mamba_attn import MambaAttentionBackendEnum
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.short_conv_attn import (
    PleShortConvAttentionBackend,
    PleShortConvAttentionMetadata,
)

from vllm.models.qwen4_exp.common.ngram_embedding import (
    Qwen4ExpPLENvFp4EmbeddingMethod,
)

from .conv_state import short_conv_paged, write_paged_state
from .disk_rows import PleDiskRows
from .embedding import (
    _ROW_BYTES,
    _ROW_VALUES,
    _SCALES_PER_ROW,
    PLEEmbedding,
)

_PLE_CONV_OP = "bailing_v3_ple_short_conv"


logger = logging.getLogger(__name__)

_SUPPORTED_KEYS = (
    "key_proj.weight",
    "value_proj.weight",
    "conv1d.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)


def _collapse(tensor: torch.Tensor, hidden_size: int) -> torch.Tensor:
    """Average hyper-connection stream blocks into one hidden-size tensor."""
    if tensor.shape[0] == hidden_size:
        return tensor.float()
    if tensor.shape[0] % hidden_size:
        raise ValueError(
            f"cannot collapse leading dim {tensor.shape[0]} to {hidden_size}"
        )
    streams = tensor.shape[0] // hidden_size
    return tensor.float().reshape(streams, hidden_size, *tensor.shape[1:]).mean(0)


def bailing_v3_ple_short_conv(
    x: torch.Tensor,
    out: torch.Tensor,
    layer_name: str,
) -> None:
    """Run the PLE dilated short conv outside the compiled graph.

    The op reads this step's request metadata and writes the paged conv state,
    so it must execute eagerly; the layer itself is looked up through the
    forward context, the same way the KDA attention op does.
    """
    layer = get_forward_context().no_compile_layers[layer_name]
    layer._fill_conv_out(x, out)


direct_register_custom_op(
    op_name=_PLE_CONV_OP,
    op_func=bailing_v3_ple_short_conv,
    mutates_args=["out"],
)


class PLELayer(nn.Module, MambaBase):
    """N-gram PLE contribution for one decoder layer."""

    def __init__(
        self,
        *,
        table_dir: str | Path,
        shell_dir: str | Path,
        hidden_size: int = 2560,
        max_num_reqs: int = 1,
        conv_kernel_size: int = 4,
        conv_dilation: int = 3,
        context_len: int = 2,
        heads_per_ngram: int = 8,
        eos_token_id: int = 0,
        alpha: float = 1.0,
        rms_eps: float = 1e-6,
        max_num_tokens: int = 4096,
        prefetch_dtype: torch.dtype = torch.bfloat16,
        global_scale: float,
        model_config: object | None = None,
        cache_config: object | None = None,
        prefix: str = "",
        num_spec_tokens: int = 0,
    ) -> None:
        super().__init__()
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.num_spec_tokens = int(num_spec_tokens)
        # Registering here is what lets bind_kv_cache and the metadata builder
        # find this layer, and what the forward uses to look up its metadata.
        if prefix:
            compilation_config = get_current_vllm_config().compilation_config
            compilation_config.static_forward_context[prefix] = self
            # The conv must run as its own graph segment with live metadata, so
            # the compiled region keeps a break around it.
            splitting_op = f"vllm::{_PLE_CONV_OP}"
            if (
                compilation_config.splitting_ops is not None
                and splitting_op not in compilation_config.splitting_ops
            ):
                compilation_config.splitting_ops.append(splitting_op)
        shell_dir = Path(shell_dir)
        weights_path = shell_dir / "shell_dequant.pt"
        if not weights_path.exists():
            raise FileNotFoundError(f"missing PLE shell checkpoint: {weights_path}")
        # The model is built inside a torch.device(...) scope, so tensors
        # created here belong on the target device. torch.load ignores that
        # scope when handed an explicit map_location, which left the graft
        # parameters on the CPU while the hidden states were on the GPU.
        target_device = torch.get_default_device()
        state = torch.load(str(weights_path), map_location=target_device)
        missing = [k for k in _SUPPORTED_KEYS if k not in state]
        if missing:
            raise KeyError(f"PLE shell checkpoint lacks {missing}")

        self.hidden_size = int(hidden_size)
        self.conv_kernel_size = int(conv_kernel_size)
        self.conv_dilation = int(conv_dilation)
        self.conv_state_len = (self.conv_kernel_size - 1) * self.conv_dilation
        self.context_len = int(context_len)
        self.heads_per_ngram = int(heads_per_ngram)
        self.emb_dim = int(state["key_proj.weight"].shape[1])
        if self.emb_dim != self.context_len * self.heads_per_ngram * 160:
            raise ValueError(
                f"PLE embedding width {self.emb_dim} does not match the n-gram shape"
            )
        self.eos_token_id = int(eos_token_id)
        self.alpha = float(alpha)
        self.rms_eps = float(rms_eps)

        self.key_proj = nn.Parameter(
            _collapse(state["key_proj.weight"], self.hidden_size).contiguous()
        )
        self.value_proj = nn.Parameter(
            _collapse(state["value_proj.weight"], self.hidden_size).contiguous()
        )
        conv = _collapse(state["conv1d.weight"], self.hidden_size)
        self.conv_weight = nn.Parameter(conv.reshape(self.hidden_size, -1).contiguous())
        self.norm_key = nn.Parameter(
            _collapse(state["norm_key.weight"], self.hidden_size).contiguous()
        )
        self.norm_query = nn.Parameter(
            _collapse(state["norm_query.weight"], self.hidden_size).contiguous()
        )
        self.norm_conv = nn.Parameter(
            _collapse(state["norm_conv.weight"], self.hidden_size).contiguous()
        )

        if self.key_proj.shape != (self.hidden_size, self.emb_dim):
            raise ValueError(f"unexpected key_proj shape {tuple(self.key_proj.shape)}")
        if self.value_proj.shape != (self.hidden_size, self.emb_dim):
            raise ValueError(
                f"unexpected value_proj shape {tuple(self.value_proj.shape)}"
            )
        if self.conv_weight.shape != (self.hidden_size, self.conv_kernel_size):
            raise ValueError(
                f"unexpected conv1d shape {tuple(self.conv_weight.shape)}"
            )

        self.embedding = PLEEmbedding(
            table_dir,
            shell_dir,
            context_len=self.context_len,
            heads_per_ngram=self.heads_per_ngram,
            global_scale=global_scale,
        )
        # Rows stay in the checkpoint shards; this stages the step's rows into
        # pinned host planes, and the decode runs on the device.
        self._max_ids = int(max_num_tokens) * self.embedding.num_heads
        self._rows = PleDiskRows(table_dir, self._max_ids)
        # The staged planes already hold one row per lookup id in order, so the
        # decode indexes them 0..count-1 instead of the global table ids.
        self.register_buffer(
            "row_index",
            torch.arange(self._max_ids, dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "row_weight",
            torch.zeros(self._max_ids, _ROW_BYTES, dtype=torch.uint8),
            persistent=False,
        )
        self.register_buffer(
            "row_scale",
            torch.zeros(self._max_ids, _SCALES_PER_ROW, dtype=torch.uint8),
            persistent=False,
        )
        self.register_buffer(
            "row_out",
            torch.zeros(self._max_ids, _ROW_VALUES, dtype=prefetch_dtype),
            persistent=False,
        )
        self.register_buffer(
            "row_scale_2",
            torch.tensor([float(global_scale)], dtype=torch.float32),
            persistent=False,
        )
        # Publishes the conv window at prefix-checkpoint block boundaries so a
        # later request can resume mid-prefill from a cached block instead of
        # replaying the sequence. Only a conv state, so no recurrent buffers.
        self._checkpoint_exporter = MambaPrefillCheckpointExporter(
            state_len=self.conv_state_len
        )
        # Filled by start_prefetch from host memory, consumed by the compiled
        # forward. A fixed buffer keeps the captured graph valid across steps.
        self.register_buffer(
            "prefetch_buf",
            torch.zeros(int(max_num_tokens), self.emb_dim, dtype=prefetch_dtype),
            persistent=False,
        )
        logger.info(
            "PLE graft active: alpha=%.4f emb_dim=%d hidden=%d table_rows=%d",
            self.alpha,
            self.emb_dim,
            self.hidden_size,
            int(self.embedding.num_rows),
        )


    def _row_rms(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + self.rms_eps)

    def _gate(self, key: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        """Gate exactly as _ple_gate_kernel computes it, including rounding."""
        dtype = hidden.dtype
        eps = self.rms_eps
        k = key.float()
        q = hidden.float()
        k_n = (
            k * self._row_rms(k) * (1.0 + self.norm_key.float())
        ).to(dtype)
        q_n = (
            q * self._row_rms(q) * (1.0 + self.norm_query.float())
        ).to(dtype)
        products = (k_n.float() * q_n.float()).to(dtype)
        dot = products.float().sum(dim=-1, keepdim=True).to(dtype)
        d = (dot.float() / math.sqrt(self.hidden_size)).to(dtype)
        d_f = d.float()
        sign = torch.where(d_f < 0, -1.0, torch.zeros_like(d_f))
        sign = torch.where(d_f > 0, 1.0, sign)
        magnitude = torch.sqrt(torch.clamp(d_f.abs(), min=1e-6)).to(dtype)
        # sigmoid itself runs in float32 over the rounded inputs.
        return torch.sigmoid(sign * magnitude.float()).to(dtype)

    def _run_conv_group(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_reqs: int,
        max_len: int,
        has_initial_state: torch.Tensor | None,
        num_accepted: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run one request group and scatter its new state into the cache."""
        if num_reqs == 0 or x.shape[0] == 0:
            return x.new_zeros((x.shape[0], self.hidden_size))
        conv, new_state = short_conv_paged(
            x,
            conv_state,
            self.conv_weight,
            state_indices,
            query_start_loc,
            num_reqs,
            max_len,
            self.conv_state_len,
            self.conv_dilation,
            num_accepted=num_accepted,
            has_initial_state=has_initial_state,
        )
        lengths = query_start_loc[1 : num_reqs + 1].to(torch.int64) - query_start_loc[
            :num_reqs
        ].to(torch.int64)
        write_paged_state(
            conv_state, state_indices, new_state, lengths, state_len=self.conv_state_len
        )
        return conv

    def _fill_conv_out(self, x: torch.Tensor, out: torch.Tensor) -> None:
        """Fill `out` with the dilated conv over the paged short-conv state.

        `x` is the rms-normalised gated stream for the scheduled tokens. The
        layer metadata names one state slot per request, so the same kernel
        serves decode, chunked prefill and speculative verification. Without
        layer metadata (profiling, attention-free dummy batches) the conv
        contributes nothing, matching the donor layer.

        This runs outside the compiled graph, from a splitting op: the state
        routing must be read from the live request metadata on every step, not
        baked into the traced graph at capture time.
        """
        num_tokens, hidden_size = x.shape
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            out.zero_()
            return
        metadata = attn_metadata.get(self.prefix)
        if metadata is None:
            out.zero_()
            return
        if not isinstance(metadata, PleShortConvAttentionMetadata):
            raise TypeError(
                f"PLE short conv expects PleShortConvAttentionMetadata for "
                f"'{self.prefix}', got {type(metadata).__name__}"
            )

        conv_state = self.kv_cache[0]
        # Canonicalise both backend cache layouts to [slot, channel, window].
        if not is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        capacity = self.conv_state_len + self.num_spec_tokens
        if not getattr(self, "_conv_logged", False):
            # One line of proof that the layer found its metadata and its paged
            # state; the profiling fallback above is otherwise indistinguishable
            # from a working conv in the engine log.
            self._conv_logged = True
            logger.info(
                "PLE short conv active: state_len=%d capacity=%d spec_tokens=%d",
                self.conv_state_len,
                capacity,
                self.num_spec_tokens,
            )
        if conv_state.size(-1) < capacity:
            raise RuntimeError(
                "PLE short-conv cache is too small: got "
                f"{conv_state.size(-1)} columns, need {capacity}"
            )
        conv_state = conv_state[..., -capacity:]

        num_actual = int(metadata.num_actual_tokens)
        x = x[:num_actual]
        conv_out = x.new_zeros((num_actual, hidden_size))
        non_spec_tokens = None
        x_non_spec = None

        if metadata.spec_sequence_masks is not None:
            spec_rows = int(metadata.num_spec_decodes)
            assert metadata.spec_state_indices_tensor is not None
            assert metadata.spec_query_start_loc is not None
            assert metadata.num_accepted_tokens is not None
            spec_tokens = metadata.spec_token_indx
            if spec_tokens is not None:
                assert metadata.non_spec_token_indx is not None
                spec_tokens = spec_tokens.to(torch.int64)
                non_spec_tokens = metadata.non_spec_token_indx.to(torch.int64)
                x_spec = x.index_select(0, spec_tokens)
            else:
                x_spec = x
            spec_conv = self._run_conv_group(
                x_spec,
                conv_state,
                metadata.spec_state_indices_tensor[:spec_rows],
                metadata.spec_query_start_loc,
                spec_rows,
                int(metadata.spec_query_len),
                None,
                metadata.num_accepted_tokens,
            )
            if spec_tokens is None:
                conv_out = spec_conv
            else:
                conv_out.index_copy_(0, spec_tokens, spec_conv)
                x_non_spec = x.index_select(0, non_spec_tokens)
        else:
            x_non_spec = x

        if x_non_spec is not None and x_non_spec.shape[0] > 0:
            state_indices = metadata.state_indices_tensor
            if state_indices is None:
                raise RuntimeError("PLE short conv has no non-spec state indices")
            num_decodes = int(metadata.num_decodes)
            num_prefills = int(metadata.num_prefills)
            # One row per request: a concrete decode carries its token, a
            # graph-padded row carries a NULL slot and a zero-length query.
            non_spec_conv = x_non_spec.new_zeros(x_non_spec.shape)

            if num_decodes > 0:
                query_start_loc_d = metadata.query_start_loc_d
                if query_start_loc_d is None:
                    # Plain decode scheduling is one token per request.
                    query_start_loc_d = torch.arange(
                        num_decodes + 1, dtype=torch.int64, device=x.device
                    )
                else:
                    query_start_loc_d = query_start_loc_d[: num_decodes + 1]
                has_initial_d = metadata.has_initial_states_d
                non_spec_conv[:num_decodes] = self._run_conv_group(
                    x_non_spec[:num_decodes],
                    conv_state,
                    state_indices[:num_decodes],
                    query_start_loc_d,
                    num_decodes,
                    1,
                    None if has_initial_d is None else has_initial_d[:num_decodes],
                )

            if num_prefills > 0:
                has_initial_p = metadata.has_initial_states_p
                if has_initial_p is None:
                    raise RuntimeError(
                        "PLE short conv needs has_initial_states_p for prefills"
                    )
                prefills = slice(
                    num_decodes, num_decodes + num_prefills
                )
                non_spec_conv[num_decodes:] = self._run_conv_group(
                    x_non_spec[num_decodes:],
                    conv_state,
                    state_indices[prefills],
                    metadata.query_start_loc_p,
                    num_prefills,
                    int(metadata.max_prefill_query_len),
                    has_initial_p[:num_prefills],
                )

            if metadata.checkpoint is not None and num_prefills > 0:
                # The checkpoint table is laid out over the non-spec rows, in
                # the same order as `x_non_spec` (decodes then prefills).
                self._checkpoint_exporter.export(
                    metadata.checkpoint,
                    raw_qkv=x_non_spec,
                    conv_state=conv_state,
                    cu_seqlens=metadata.non_spec_query_start_loc,
                )

            if non_spec_tokens is None:
                conv_out = non_spec_conv
            else:
                conv_out.index_copy_(0, non_spec_tokens, non_spec_conv)

        out[:num_actual] = conv_out

    # -- MambaBase contract -------------------------------------------------
    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return MambaAttentionBackendEnum.SHORT_CONV

    @property
    def is_kv_cache_tp_replicated(self) -> bool:
        return True

    def get_attn_backend(self) -> type[PleShortConvAttentionBackend]:
        return PleShortConvAttentionBackend

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        if self.model_config is None or self.cache_config is None:
            raise ValueError("PLE layer needs model_config and cache_config")
        return MambaStateDtypeCalculator.short_conv_state_dtype(
            self.model_config.dtype, self.cache_config.mamba_cache_dtype
        )

    def get_state_shape(self) -> tuple[tuple[int, ...]]:
        return MambaStateShapeCalculator.short_conv_state_shape(
            tp_world_size=1,
            intermediate_size=self.hidden_size,
            conv_kernel=self.conv_state_len + 1,
            num_spec=self.num_spec_tokens,
        )

    def get_cache_checkpoint_alignment(self) -> int | None:
        # The exporter below can write the conv window for any checkpoint
        # position the scheduler picks, so no extra token alignment is needed.
        return 1

    def start_prefetch(self, ngram_ids: torch.Tensor) -> None:
        """Resolve this step's table rows before the model runs.

        `ngram_ids` is [T, context_len] of donor token ids, built by the model
        state on the host (the Ling and donor tokenizations do not nest, so the
        boundary arithmetic cannot live in donor position space here).

        The NVFP4 shard reads are host work and must happen outside any capture
        context; the model state calls this from prepare_inputs.
        """
        num_tokens = int(ngram_ids.shape[0])
        if num_tokens > self.prefetch_buf.shape[0]:
            raise RuntimeError(
                f"PLE prefetch overflow: {num_tokens} tokens exceeds reserved "
                f"{self.prefetch_buf.shape[0]}"
            )
        rows = self.embedding.hash_ids(ngram_ids)
        count = rows.numel()
        if count > self._max_ids:
            raise RuntimeError(
                f"PLE row staging overflow: {count} rows exceeds {self._max_ids}"
            )
        weight, scale = self._rows.stage(rows)
        self.row_weight[:count].copy_(weight, non_blocking=True)
        self.row_scale[:count].copy_(scale, non_blocking=True)
        # Decode on the device with the upstream Qwen4Exp NVFP4 PLE kernel. The
        # staged planes are dense, so the ids are their own row order.
        Qwen4ExpPLENvFp4EmbeddingMethod.decode_rows(
            self.row_weight,
            self.row_scale,
            self.row_scale_2,
            self.row_index[:count],
            self.row_out[:count],
            0,
            count,
        )
        self.prefetch_buf[:num_tokens].copy_(
            self.row_out[:count].view(num_tokens, self.emb_dim)
        )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Return the PLE contribution for hidden [T, H]; caller adds it."""
        num_tokens = int(hidden.shape[0])
        if hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                f"PLE expects hidden width {self.hidden_size}, got {hidden.shape[-1]}"
            )

        dtype = hidden.dtype
        emb = self.prefetch_buf[:num_tokens].to(self.key_proj.dtype)

        key = (emb @ self.key_proj.t()).to(dtype)
        value = (emb @ self.value_proj.t()).to(dtype)
        gate = self._gate(key, hidden)
        gated = (gate.float() * value.float()).to(dtype)

        # The conv consumes the rms-normalised gated stream, not gated itself.
        normed = (
            gated.float()
            * self._row_rms(gated.float())
            * (1.0 + self.norm_conv.float())
        )

        # conv1d materialises its output dtype before SiLU.
        conv = normed.new_zeros(normed.shape)
        torch.ops.vllm.bailing_v3_ple_short_conv(normed, conv, self.prefix)
        conv = conv.to(dtype)
        conv_out = (conv.float() * torch.sigmoid(conv.float())).to(dtype)

        contribution = (gated.float() + conv_out.float()) * self.alpha
        return contribution.to(dtype)

