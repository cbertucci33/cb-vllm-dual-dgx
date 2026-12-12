# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side staging of PLE rows read from the checkpoint shards.

This follows the Qwen4Exp PLE disk offload path in
vllm/models/qwen4_exp/nvidia/ngram_embedding.py: the step row ids are
deduplicated, their page runs are queued with POSIX_FADV_WILLNEED, and the
rows are then read with preadv into pinned host planes. Rows stay packed and
are decoded on the GPU, so no table is materialised in host or device memory.
"""

from __future__ import annotations

import mmap
import os
from pathlib import Path

import torch

from .embedding import _ROW_BYTES, _SCALES_PER_ROW, _read_shard_header


class PleDiskRows:
    """Read PLE table rows from the shard files on demand."""

    def __init__(self, table_dir: str | Path, max_ids: int) -> None:
        table_dir = Path(table_dir)
        paths = sorted(table_dir.glob("ple-*-of-*.safetensors"))
        if not paths:
            raise FileNotFoundError(f"no PLE shards under {table_dir}")
        self._shards = [_read_shard_header(str(path)) for path in paths]
        rows = self._shards[0]["rows"]
        if any(shard["rows"] != rows for shard in self._shards):
            raise ValueError("PLE shards disagree on row count")
        self.rows_per_shard = rows
        self.num_rows = rows * len(self._shards)
        self._fds = [os.open(shard["path"], os.O_RDONLY) for shard in self._shards]
        # Host tables: the model is built inside a cuda default-device scope, so
        # the device has to be explicit here too.
        self._weight_bases = torch.tensor(
            [shard["weight_offset"] for shard in self._shards],
            dtype=torch.long,
            device="cpu",
        )
        self._scale_bases = torch.tensor(
            [shard["scale_offset"] for shard in self._shards],
            dtype=torch.long,
            device="cpu",
        )
        self._host_weight = self._plane(_ROW_BYTES, max_ids)
        self._host_scale = self._plane(_SCALES_PER_ROW, max_ids)
        self._distinct_weight = self._plane(_ROW_BYTES, max_ids)
        self._distinct_scale = self._plane(_SCALES_PER_ROW, max_ids)

    @staticmethod
    def _plane(width: int, max_ids: int) -> torch.Tensor:
        # Explicit CPU device: the model is built inside a cuda default-device
        # scope, where pin_memory alone would request a pinnable CUDA tensor.
        return torch.empty(
            max_ids, width, dtype=torch.uint8, device="cpu", pin_memory=True
        )

    def stage(self, row_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Stage the rows of row_ids into pinned host planes."""
        row_ids = row_ids.flatten().to(device="cpu", dtype=torch.int64)
        count = row_ids.numel()
        ids, inverse = row_ids.unique(return_inverse=True)
        if ids.numel() and not 0 <= int(ids[0]) <= int(ids[-1]) < self.num_rows:
            raise IndexError(
                f"PLE row id out of range: [{int(ids[0])}, {int(ids[-1])}] "
                f"for table of {self.num_rows} rows"
            )
        shard = (ids // self.rows_per_shard).contiguous()
        local = (ids - shard * self.rows_per_shard).contiguous()
        for host, distinct, width, bases in (
            (self._host_weight, self._distinct_weight, _ROW_BYTES, self._weight_bases),
            (self._host_scale, self._distinct_scale, _SCALES_PER_ROW, self._scale_bases),
        ):
            rows = distinct[: ids.numel()]
            self._read_rows(width, bases, shard, local, rows)
            torch.index_select(rows, 0, inverse, out=host[:count])
        return self._host_weight[:count], self._host_scale[:count]

    def _read_rows(
        self,
        width: int,
        bases: torch.Tensor,
        shard: torch.Tensor,
        local: torch.Tensor,
        rows: torch.Tensor,
    ) -> None:
        """Read one plane of rows for sorted distinct ids into rows."""
        page = mmap.PAGESIZE
        start = bases[shard] + local * width
        first = start // page
        last = (start + width - 1) // page
        run = torch.ones_like(first, dtype=torch.bool)
        run[1:] = (first[1:] > last[:-1] + 1) | (shard[1:] != shard[:-1])
        # Queue every page run before the serial reads.
        for fd, lo, hi in zip(
            [self._fds[index] for index in shard[run].tolist()],
            first[run].tolist(),
            last[run.roll(-1)].tolist(),
        ):
            os.posix_fadvise(fd, lo * page, (hi - lo + 1) * page, os.POSIX_FADV_WILLNEED)
        view = rows.numpy()
        for row, index, offset in zip(view, shard.tolist(), start.tolist()):
            fd = self._fds[int(index)]
            if os.preadv(fd, [memoryview(row)], int(offset)) != width:
                raise ValueError(
                    f"PLE shard file {os.readlink(f'/proc/self/fd/{fd}')} is "
                    f"truncated at offset {offset}"
                )

    def warm(self) -> None:
        """Queue the whole table for readahead (first-request speed-up)."""
        for fd, shard in zip(self._fds, self._shards):
            os.posix_fadvise(fd, 0, shard["rows"] * _ROW_BYTES, os.POSIX_FADV_WILLNEED)

