# SPDX-License-Identifier: Apache-2.0
"""N-gram hashing and shard geometry for the Ling PLE table.

This module no longer reads table rows. The rows are staged straight from the
checkpoint shards by `disk_rows.PleDiskRows`, the same way vLLM's Qwen4Exp PLE
disk offload does, and decoded on the device. What stays here is the
checkpoint-specific part: the donor-tokenizer n-gram hash that turns a token's
context into table row ids, plus the shard header parse both paths share.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

_ROW_BYTES = 80
_ROW_VALUES = _ROW_BYTES * 2  # 160 nibbles
_SCALES_PER_ROW = 10
_GROUP = 16


def _read_shard_header(path: str) -> dict:
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    base = 8 + header_len
    weight = header["weight"]
    scale = header["weight_scale"]
    if list(weight["shape"])[1] != _ROW_BYTES:
        raise ValueError(f"{path}: unexpected row width {weight['shape']}")
    if list(scale["shape"])[1] != _SCALES_PER_ROW:
        raise ValueError(f"{path}: unexpected scale width {scale['shape']}")
    return {
        "path": path,
        "rows": int(weight["shape"][0]),
        "weight_offset": base + weight["data_offsets"][0],
        "scale_offset": base + scale["data_offsets"][0],
    }


class PLEEmbedding:
    """N-gram hash + NVFP4 gather for one PLE layer."""

    def __init__(
        self,
        table_dir: str | Path,
        shell_dir: str | Path,
        *,
        context_len: int = 2,
        heads_per_ngram: int = 8,
        global_scale: float,
    ) -> None:
        shell_dir = Path(shell_dir)
        self.context_len = int(context_len)
        self.heads_per_ngram = int(heads_per_ngram)
        self.num_heads = self.context_len * self.heads_per_ngram
        self.multipliers = self._load_i64(shell_dir / "ple_embedding_layer_multipliers.bin")
        self.sizes = self._load_i64(shell_dir / "ple_embedding_ngram_heads_vocab_sizes.bin")
        self.offsets = self._load_i64(shell_dir / "ple_embedding_ngram_heads_offsets.bin")
        if self.multipliers.numel() != self.context_len + 1:
            raise ValueError("PLE layer multipliers do not match the context length")
        if self.sizes.numel() != self.num_heads or self.offsets.numel() != self.num_heads:
            raise ValueError("PLE head tables do not match the head count")
        if bool((self.sizes <= 0).any()):
            raise ValueError("PLE head vocab sizes must be positive")
        # Row geometry only; the rows themselves are read from the shard files
        # on demand by disk_rows.
        if not (global_scale > 0.0):
            raise ValueError(f"PLE global scale must be positive, got {global_scale}")
        paths = sorted(Path(table_dir).glob("ple-*-of-*.safetensors"))
        if not paths:
            raise FileNotFoundError(f"no PLE shards under {table_dir}")
        shards = [_read_shard_header(str(p)) for p in paths]
        rows = shards[0]["rows"]
        if any(shard["rows"] != rows for shard in shards):
            raise ValueError("PLE shards disagree on row count")
        self.num_rows = rows * len(shards)

    @staticmethod
    def _load_i64(path: Path) -> torch.Tensor:
        if not path.exists():
            raise FileNotFoundError(f"missing PLE shell asset: {path}")
        return torch.from_numpy(np.fromfile(str(path), dtype="<i8").copy())

    def hash_ids(self, ngram_ids: torch.Tensor) -> torch.Tensor:
        """Map per-position donor n-gram ids to embedding rows.

        `ngram_ids` is [T, context_len] holding, for each token position, the
        donor token ids of its n-gram context, nearest first.  The boundary
        arithmetic lives on the host (DonorAligner) because the Ling and donor
        tokenizations do not nest, so this stays a pure device computation in
        donor id space.
        """
        width = self.context_len + 1
        if ngram_ids.dim() != 2 or ngram_ids.shape[1] != width:
            raise ValueError(
                f"expected [T, {width}] n-gram ids, got {tuple(ngram_ids.shape)}"
            )
        device = ngram_ids.device
        multipliers = self.multipliers.to(device=device)
        sizes = self.sizes.to(device=device)
        offsets = self.offsets.to(device=device)

        num_heads = self.num_heads
        # Every head keeps its own accumulator: the first tap seeds all of them,
        # then each extra tap only feeds the heads that span more context.
        mixed = (ngram_ids[:, 0:1] * multipliers[0]).expand(-1, num_heads)
        head_order = torch.arange(num_heads, device=device) // self.heads_per_ngram + 2
        zero = torch.zeros_like(mixed)
        for shift in range(1, self.context_len + 1):
            term = (ngram_ids[:, shift : shift + 1] * multipliers[shift]).expand(-1, num_heads)
            use = (head_order > shift).unsqueeze(0)
            mixed = mixed ^ torch.where(use, term, zero)

        remainders = torch.remainder(mixed, sizes.unsqueeze(0))
        return remainders + offsets.unsqueeze(0)


