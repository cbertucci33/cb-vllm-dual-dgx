# SPDX-License-Identifier: Apache-2.0
"""Model-runner state for the Ling PLE n-gram inputs."""

from __future__ import annotations

from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState
from vllm.v1.worker.gpu.states import RequestState

from . import engram_config
from .ple_layer import PLELayer
from .tokens import DonorAligner, RequestAligner

class BailingPLEModelState(MambaHybridModelState):
    """Build the PLE donor n-gram ids for every step.

    All host work lives here: `prepare_inputs` runs before any capture context,
    so decoding, re-tokenization and table row resolution can be plain Python.
    The model forward then only reads prebuilt device tensors.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        config = vllm_config.model_config.hf_text_config
        engram = engram_config(config) or {}
        self.ngram_context_len = int(engram.get("ngram_context_len", 2))
        if self.ngram_context_len <= 0:
            raise ValueError("PLE n-gram context length must be >= 1")
        self.ngram_eos_token_id = int(
            engram.get("eos_token_id", getattr(config, "eos_token_id", 0))
        )
        self._tokenizer_base = engram.get("tokenizer_base")
        self._tokenizer_donor = engram.get("tokenizer_donor")
        if not self._tokenizer_base or not self._tokenizer_donor:
            raise ValueError(
                "PLE needs tokenizer_base and tokenizer_donor to align Ling ids "
                "onto donor ids"
            )
        self._aligner: DonorAligner | None = None
        self._request_aligners: dict[int, RequestAligner] = {}

        # The conv state keeps `num_spec` extra columns so a speculative step can
        # roll back to the accepted prefix; the layer reads them from its shape.

        max_tokens = int(vllm_config.scheduler_config.max_num_batched_tokens)
        self.max_ple_tokens = max_tokens
        # Device buffer read by the compiled forward; host staging is pinned so the
        # copy is legal even if it ever lands inside a capture context.
        # One column per donor token the hash spans: the token itself plus its
        # n-gram history.
        self.ngram_width = self.ngram_context_len + 1
        self.ple_ngram_ids = torch.zeros(
            max_tokens, self.ngram_width, dtype=torch.int64, device=self.device
        )
        self._ngram_stage = torch.zeros(
            max_tokens, self.ngram_width, dtype=torch.int64, pin_memory=True
        )

        self.ple_query_start_loc = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.int32, device=self.device
        )
        self._ple_layers = [
            module for module in model.modules() if isinstance(module, PLELayer)
        ]

    # -- alignment ---------------------------------------------------------
    def _get_aligner(self) -> DonorAligner:
        if self._aligner is None:
            self._aligner = DonorAligner(
                self._tokenizer_base, self._tokenizer_donor, self.ngram_eos_token_id
            )
        return self._aligner

    def _aligner_for(self, req_index: int) -> RequestAligner:
        aligner = self._request_aligners.get(req_index)
        if aligner is None:
            aligner = RequestAligner(self._get_aligner())
            self._request_aligners[req_index] = aligner
        return aligner

    def _build_ngram_ids(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> torch.Tensor:
        """Fill ple_ngram_ids with donor n-gram ids for the scheduled tokens."""
        num_reqs = input_batch.num_reqs
        # Host mirrors only. Reading the device tensors here (`.tolist()`) forces
        # a sync in the middle of the pipelined step queue, which deadlocks the
        # engine under speculative decoding.
        qsl = input_batch.query_start_loc_np[: num_reqs + 1]
        stage = self._ngram_stage
        if num_reqs == 0:
            stage.zero_()
            self.ple_ngram_ids.copy_(stage, non_blocking=True)
            return self.ple_ngram_ids

        request_indices = input_batch.idx_mapping_np[:num_reqs]
        computed = req_states.num_computed_tokens_np
        # Same rule for the token rows: when the runner keeps them in UVA, read
        # the pinned host view instead of the device alias, which would stage a
        # device->host copy per step.
        uva_buf = getattr(req_states.all_token_ids, "_uva_buf", None)
        host_ids = uva_buf.np if uva_buf is not None else None
        all_ids = None if host_ids is not None else req_states.all_token_ids.gpu
        for slot_pos in range(num_reqs):
            req_index = int(request_indices[slot_pos])
            start, end = int(qsl[slot_pos]), int(qsl[slot_pos + 1])
            if end <= start:
                continue
            aligner = self._aligner_for(req_index)
            first = int(computed[req_index])
            last = first + (end - start)
            have = len(aligner.base_ids)
            if last > have:
                # A fresh request may resume from a prefix-cache hit, so the
                # aligner can be behind by more than one step. Read the missing
                # Ling ids and align them.
                if host_ids is not None:
                    new_ids = host_ids[req_index, have:last].tolist()
                else:
                    new_ids = all_ids[req_index, have:last].tolist()
                aligner.extend(new_ids)
            rows = aligner.ngram_rows(first, last, self.ngram_width)
            stage[start:end] = torch.tensor(rows, dtype=torch.int64)
        if int(qsl[num_reqs]) < stage.shape[0]:
            stage[int(qsl[num_reqs]) :].zero_()
        self.ple_ngram_ids.copy_(stage, non_blocking=True)
        return self.ple_ngram_ids

    # -- state -------------------------------------------------------------
    def add_request(self, req_index: int, new_req_data: Any) -> None:
        super().add_request(req_index, new_req_data)
        # The aligner is the only per-request host state left: the conv window
        # lives in the paged cache and is owned by the runner.
        self._request_aligners.pop(req_index, None)

    def prepare_inputs(
        self,
        input_batch: InputBatch,
        req_states: RequestState,
    ) -> dict[str, Any]:
        model_inputs = super().prepare_inputs(input_batch, req_states)

        num_reqs_padded = input_batch.num_reqs_after_padding
        query_start_loc = self.ple_query_start_loc
        query_start_loc[: num_reqs_padded + 1].copy_(input_batch.query_start_loc)
        # Unused capacity reads as trailing zero-length requests.
        query_start_loc[num_reqs_padded + 1 :].copy_(input_batch.query_start_loc[-1])

        ngram_ids = self._build_ngram_ids(input_batch, req_states)
        for layer in self._ple_layers:
            layer.start_prefetch(ngram_ids[: int(query_start_loc[num_reqs_padded])])

        model_inputs.update(ple_ngram_ids=ngram_ids)
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)

        query_start_loc = self.ple_query_start_loc
        query_start_loc[0] = 0
        if num_reqs > 0:
            tokens_per_req, num_extra_tokens = divmod(num_tokens, num_reqs)
            query_lens = torch.full(
                (num_reqs,),
                tokens_per_req,
                dtype=query_start_loc.dtype,
                device=query_start_loc.device,
            )
            if num_extra_tokens > 0:
                query_lens[-num_extra_tokens:] += 1
            torch.cumsum(query_lens, dim=0, out=query_start_loc[1 : num_reqs + 1])
        query_start_loc[num_reqs + 1 :].fill_(num_tokens)

        # Dummy batches carry no request: zeros keep the prefetch buffer defined
        # without pretending to know real tokens.
        self.ple_ngram_ids.zero_()
        model_inputs.update(ple_ngram_ids=self.ple_ngram_ids)
        return model_inputs


__all__ = ["BailingPLEModelState"]