# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.layers.draft_vocab import (
    DraftVocab,
    load_draft_token_map,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import modelopt
from vllm.model_executor.layers.quantization.online.lm_head import (
    _quantize_nvfp4,
    refresh_quantized_lm_heads,
)
from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import (
    dequantize_to_dtype,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.platforms import current_platform
from vllm.utils.flashinfer import has_flashinfer_gemv_bf16_fp4_gather

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="NVFP4 rows need CUDA"
)
requires_dynamic_rows = pytest.mark.skipif(
    not (
        current_platform.is_device_capability_family(120)
        and has_flashinfer_gemv_bf16_fp4_gather()
    ),
    reason="Dynamic rows need SM12x and FlashInfer's gemv_bf16_fp4_gather",
)
TM_VOCAB, TM_HIDDEN, TM_STATIC = 4000, 512, 1333


def _token_map_drafter(monkeypatch, dynamic_rows: int):
    """An MTP-like drafter sharing a tied BF16 lm_head, as in Qwen3.5."""
    # Online methods read the model dtype from the current config.
    monkeypatch.setattr(
        "vllm.model_executor.layers.quantization.online.fp8.get_current_vllm_config",
        lambda: SimpleNamespace(model_config=SimpleNamespace(dtype=torch.bfloat16)),
    )
    drafter = nn.Module()
    drafter.lm_head = VocabParallelEmbedding(TM_VOCAB, TM_HIDDEN, disable_tp=True)
    drafter.lm_head.to("cuda", torch.bfloat16).weight.data.normal_(std=0.02)
    drafter.draft_vocab = DraftVocab(LogitsProcessor(TM_VOCAB), TM_VOCAB)
    spec = SimpleNamespace(
        draft_token_map_static_rows=TM_STATIC,
        draft_token_map_dynamic_rows=dynamic_rows or None,
    )
    load_draft_token_map(drafter, SimpleNamespace(speculative_config=spec))
    return drafter


@requires_cuda
@pytest.mark.parametrize(
    "dynamic_rows", [0, pytest.param(16, marks=requires_dynamic_rows)]
)
def test_token_map_logits_match_reference(
    default_vllm_config, dist_init, monkeypatch, dynamic_rows
):
    """Drafted logits are the NVFP4 logits of the static and the picked rows,
    and -inf everywhere else."""
    drafter = _token_map_drafter(monkeypatch, dynamic_rows)
    head, draft_vocab = drafter.lm_head, drafter.draft_vocab
    hidden = torch.randn(64, TM_HIDDEN, device="cuda", dtype=torch.bfloat16)
    out = draft_vocab.compute_logits(head, hidden).float()

    def nvfp4_logits(packed, scales, global_scale):
        rows = dequantize_to_dtype(
            packed, scales, global_scale, torch.float32, swizzle=False
        )
        return hidden.float() @ rows.t()

    expected = torch.full_like(out, float("-inf"))
    expected[:, :TM_STATIC] = nvfp4_logits(*_quantize_nvfp4(head.weight[:TM_STATIC]))
    if dynamic_rows:
        picked = out[:, TM_STATIC:].isfinite()
        assert torch.all(picked.sum(dim=-1) == dynamic_rows)
        reference = nvfp4_logits(*draft_vocab.nvfp4)
        expected[:, TM_STATIC:] = torch.where(picked, reference, float("-inf"))
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
    assert torch.equal(draft_vocab.get_top_tokens(head, hidden), out.argmax(-1))


@requires_cuda
@requires_dynamic_rows
def test_token_map_follows_target_head(default_vllm_config, dist_init, monkeypatch):
    """After a weight update of the lm_head, refreshing re-derives the static
    rows, the dynamic rows and the scorer, in place."""
    drafter = _token_map_drafter(monkeypatch, 16)
    head, draft_vocab = drafter.lm_head, drafter.draft_vocab
    ptrs = [t.data_ptr() for t in (*draft_vocab.nvfp4, draft_vocab.basis)]
    hidden = torch.randn(64, TM_HIDDEN, device="cuda", dtype=torch.bfloat16)

    def state(dv: DraftVocab) -> list[torch.Tensor]:
        static = dv.compute_logits(head, hidden)[:, :TM_STATIC]
        return [static, *dv.nvfp4, dv.basis, dv.scorer.weight]

    head.weight.data.normal_(std=0.02)
    fresh = DraftVocab(LogitsProcessor(TM_VOCAB), TM_VOCAB)
    fresh.load_static_rows(head, TM_STATIC, 16)
    # The picks themselves may break score ties either way, so compare what
    # refresh derives rather than the drafted logits.
    assert not any(map(torch.equal, state(draft_vocab), state(fresh)))

    refresh_quantized_lm_heads(drafter)
    assert all(map(torch.equal, state(draft_vocab), state(fresh)))
    assert [t.data_ptr() for t in (*draft_vocab.nvfp4, draft_vocab.basis)] == ptrs


def _nvfp4_checkpoint(vocab: int, hidden: int) -> dict[str, torch.Tensor]:
    """A ModelOpt NVFP4 lm_head as stored in the checkpoint."""
    gen = torch.Generator().manual_seed(3)
    return {
        "weight": torch.randint(
            0, 256, (vocab, hidden // 2), dtype=torch.uint8, generator=gen
        ),
        "weight_scale": (torch.rand(vocab, hidden // 16, generator=gen) + 0.5).to(
            torch.float8_e4m3fn
        ),
        "weight_scale_2": torch.tensor(0.01),
    }


@requires_cuda
@requires_dynamic_rows
@pytest.mark.parametrize("quant_method", ["W4A16_NVFP4", "NVFP4"])
def test_nvfp4_checkpoint_head_drafts_over_its_rows(
    default_vllm_config, dist_init, quant_method
):
    """An lm_head quantized to NVFP4 in the checkpoint drafts with its own
    kernel on the static rows and its checkpoint rows as dynamic rows."""
    checkpoint = _nvfp4_checkpoint(TM_VOCAB, TM_HIDDEN)
    if quant_method == "NVFP4":
        checkpoint["input_scale"] = torch.tensor(0.01)
    quant_config = modelopt.ModelOptNvFp4Config(
        quant_method=quant_method, is_checkpoint_nvfp4_serialized=True
    )
    with torch.device("cuda"):
        head = ParallelLMHead(
            TM_VOCAB,
            TM_HIDDEN,
            params_dtype=torch.bfloat16,
            quant_config=quant_config,
            prefix="lm_head",
            disable_tp=True,
        )
    draft_vocab = DraftVocab(
        LogitsProcessor(TM_VOCAB), TM_VOCAB, keep_quantized_head=True
    )
    weights = [("lm_head." + n, w) for n, w in checkpoint.items()]
    params = dict(head.named_parameters())
    for name, weight in draft_vocab.keep_head_weights(weights, head):
        param = params[name.removeprefix("lm_head.")]
        param.weight_loader(param, weight.cuda())
    head.quant_method.process_weights_after_loading(head)
    draft_vocab.load_static_rows(head, TM_STATIC, 16)
    assert not draft_vocab.head_weights

    hidden = torch.randn(64, TM_HIDDEN, device="cuda", dtype=torch.bfloat16)
    out = draft_vocab.compute_logits(head, hidden).float()
    full = LogitsProcessor(TM_VOCAB)(head, hidden).float()
    torch.testing.assert_close(out[:, :TM_STATIC], full[:, :TM_STATIC])
    picked = out[:, TM_STATIC:].isfinite()
    assert torch.all(picked.sum(dim=-1) == 16)
    rows = dequantize_to_dtype(
        checkpoint["weight"],
        checkpoint["weight_scale"],
        checkpoint["weight_scale_2"],
        torch.float32,
        swizzle=False,
    )
    reference = (hidden.float() @ rows.cuda().t())[:, TM_STATIC:]
    torch.testing.assert_close(
        out[:, TM_STATIC:][picked], reference[picked], atol=1e-2, rtol=1e-2
    )
