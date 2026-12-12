# SPDX-License-Identifier: Apache-2.0
"""Paged short-conv state for the PLE graft.

Ported from the in-tree reference `_short_conv_dilated_spec_pytorch` (tests/models/qwen4_exp/test_ple.py),
which is the PyTorch twin of the Triton read/writeback pair used by the donor PLE layer.  Everything here is
plain tensor arithmetic with static shapes so it stays capturable: the only Python loops are over constexpr
kernel taps and the unrolled packing width.

Two modes:
  * prefill/decode  - one query token per request (or a chunk), state written as the last `state_len` rows
  * spec            - several candidate tokens per request; state keeps `state_len + num_spec` rows and each
                      forward rolls back to the last accepted token via `num_accepted_tokens - 1`
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

NULL_BLOCK_ID = -1


def _pack_inputs(
    x: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: int,
    max_len: int,
    hidden_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack variable-length rows into [num_reqs + 1, H, max_len] for conv1d."""
    q_starts = query_start_loc[: num_reqs + 1].to(torch.int64)
    total_real = q_starts[num_reqs]
    positions = torch.arange(x.size(0), device=x.device, dtype=torch.int64)
    req_indices = torch.searchsorted(q_starts[1:], positions, right=True)
    valid_tokens = (positions < total_real) & (req_indices < num_reqs)
    clamped = req_indices.clamp_max(max(num_reqs - 1, 0))
    col_indices = (positions - q_starts[clamped]).clamp_(0, max_len - 1)
    pack_req = torch.where(valid_tokens, clamped, torch.full_like(req_indices, num_reqs))
    pack_col = torch.where(valid_tokens, col_indices, torch.zeros_like(col_indices))
    packed = x.new_zeros((num_reqs + 1, max_len, hidden_size))
    packed[pack_req, pack_col] = x
    return packed.transpose(1, 2).contiguous(), pack_req, pack_col, valid_tokens


def _gather_state(
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    rollback: torch.Tensor,
    state_len: int,
    hidden_size: int,
    require_init: torch.Tensor | None,
) -> torch.Tensor:
    """Return [num_reqs, H, state_len] rows, rolled back and zero-filled when unowned."""
    num_reqs = state_indices.numel()
    valid = state_indices != NULL_BLOCK_ID
    safe = torch.where(valid, state_indices, torch.zeros_like(state_indices))
    cached = conv_state.index_select(0, safe.to(torch.int64)).to(torch.float32)
    if cached.dim() == 3 and cached.shape[1] != hidden_size:
        cached = cached.transpose(1, 2)
    offsets = torch.arange(state_len, device=conv_state.device, dtype=torch.int64)
    gather_idx = rollback.view(-1, 1) + offsets.view(1, -1)
    state = cached.gather(2, gather_idx.unsqueeze(1).expand(-1, hidden_size, -1))
    keep = valid.view(num_reqs, 1, 1)
    if require_init is not None:
        keep = keep & require_init.view(num_reqs, 1, 1).to(torch.bool)
    return torch.where(keep, state, torch.zeros_like(state))


def short_conv_paged(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    state_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_reqs: int,
    max_len: int,
    state_len: int,
    dilation: int,
    *,
    num_accepted: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the dilated short conv against paged state.

    Returns (conv_output, new_state). `new_state` is [num_reqs, state_len (+num_spec), H]
    and must be written back through `state_indices` by the caller.
    """
    hidden_size = x.size(-1)
    packed, pack_req, pack_col, valid_tokens = _pack_inputs(
        x, query_start_loc, num_reqs, max_len, hidden_size
    )

    if state_len > 0:
        if num_accepted is not None:
            rollback = num_accepted[:num_reqs].to(torch.int64).sub(1).clamp_(0, max_len - 1)
        else:
            rollback = torch.zeros(num_reqs, device=x.device, dtype=torch.int64)
        state = _gather_state(
            conv_state, state_indices, rollback, state_len, hidden_size,
            has_initial_state if num_accepted is None else None,
        )
        dummy = state.new_zeros((1, hidden_size, state_len))
        history = torch.cat((torch.cat((state, dummy), dim=0), packed), dim=-1)
    else:
        history = packed
        state = None

    conv = F.conv1d(
        history,
        conv_weight.unsqueeze(1).contiguous(),
        groups=history.size(1),
        dilation=dilation,
    )
    conv = conv.transpose(1, 2).contiguous()
    out = conv[pack_req, pack_col]
    # Padding rows carry a NULL block id: the reference kernels drop their
    # output entirely, so do the same instead of leaking a conv of the dummy
    # state row back into the padded tail of the batch. Padded tokens are routed
    # to the sink row (`pack_req == num_reqs`), which is masked out here; the
    # clamp keeps the gather in range without a host-side scalar fill, which
    # CUDA graph capture rejects.
    row_valid = (
        state_indices.to(torch.int64).reshape(-1)[:num_reqs] != NULL_BLOCK_ID
    )
    token_valid = row_valid[pack_req.clamp_max(max(num_reqs - 1, 0))] & (
        pack_req < num_reqs
    )
    out = out * (valid_tokens & token_valid).view(-1, 1).to(out.dtype)

    if state is None:
        return out, state
    if num_accepted is not None:
        # Keep the speculative candidates; the next forward rolls back into them.
        capacity = state_len + max_len - 1
        new_state = history[:num_reqs, :, 1 : capacity + 1].transpose(1, 2).contiguous()
    else:
        # Rows are left-aligned inside the packed width, so the tail of the
        # request sits at [length, length + state_len), not at the end of the buffer.
        lengths = (
            query_start_loc[1 : num_reqs + 1].to(torch.int64)
            - query_start_loc[:num_reqs].to(torch.int64)
        )
        offsets = torch.arange(state_len, device=x.device, dtype=torch.int64)
        win = lengths.view(-1, 1) + offsets.view(1, -1)
        gather = win.unsqueeze(1).expand(-1, hidden_size, -1)
        new_state = history[:num_reqs].gather(2, gather).transpose(1, 2).contiguous()
    return out, new_state


def write_paged_state(
    conv_state: torch.Tensor,
    state_indices: torch.Tensor,
    new_state: torch.Tensor,
    lengths: torch.Tensor,
    *,
    state_len: int,
) -> None:
    """Scatter `new_state` back into the paged conv-state cache, in place.

    `conv_state` is [blocks, hidden, capacity] (dim-first; callers canonicalize
    before calling) and `new_state` is what `short_conv_paged` returned for the
    same rows. A row is written only when its block id is valid and its query
    is non-empty, and column `p` only while `p < state_len + len - 1`: that
    keeps the speculative candidates beyond the accepted prefix for the next
    rollback and leaves graph-padding rows untouched.
    """
    idx = state_indices.to(device=conv_state.device, dtype=torch.int64).reshape(-1)
    lens = lengths.to(device=conv_state.device, dtype=torch.int64).reshape(-1)
    rows = int(new_state.shape[0])
    if idx.numel() < rows or lens.numel() < rows:
        raise ValueError(
            f"state write mismatch: {rows} state rows, {idx.numel()} indices, "
            f"{lens.numel()} lengths"
        )
    idx, lens = idx[:rows], lens[:rows]
    valid = idx != NULL_BLOCK_ID
    safe = torch.where(valid, idx, torch.zeros_like(idx))
    width = min(int(new_state.shape[1]), int(conv_state.shape[-1]))
    positions = torch.arange(width, device=conv_state.device, dtype=torch.int64)
    update = (
        (lens > 0).view(rows, 1)
        & (positions.view(1, -1) < state_len + lens.view(rows, 1) - 1)
        & valid.view(rows, 1)
    )
    existing = conv_state.index_select(0, safe)
    dst = existing[:, :, :width]
    src = new_state.transpose(1, 2)[:, :, :width].to(existing.dtype)
    dst.copy_(torch.where(update[:, None, :], src, dst))
    conv_state.index_copy_(0, safe, existing)