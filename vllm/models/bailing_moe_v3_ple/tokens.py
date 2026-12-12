# SPDX-License-Identifier: Apache-2.0
"""Map Ling token positions onto donor (Qwen) token space.

The tokenizers do not nest: one Ling token can cover several donor tokens and
vice versa, so no Ling-position -> single-donor-id function reproduces the donor
n-grams the PLE table was trained on.  Each Ling position i records k(i) = how
many donor tokens end at or before the end of Ling token i; the PLE hash for
position i then uses donor ids k(i)-1, k(i)-2, ... always in donor space.

Spans are derived from the token bytes, not from re-encoding decoded text: a
re-encode can legitimately produce a different token count (special tokens,
normalisation), which made the text round-trip an unreliable contract.

`RequestAligner` extends incrementally: only a window of the tail is
re-tokenized on each step, because BPE cannot merge across more than one token
length, so everything ending before the window is final.  The window must stay
larger than the longest donor token; the differential test checks the
incremental result against a full re-alignment after every chunk.
"""

from __future__ import annotations

import bisect
import codecs

from tokenizers import Tokenizer


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte-level alphabet (the mapping ByteLevel BPE uses)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(
        range(ord("®"), ord("ÿ") + 1)
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {ch: b for b, ch in _BYTE_ENCODER.items()}


class DonorAligner:
    """Align one request Ling ids onto donor token ids."""

    def __init__(self, base_path: str, donor_path: str, eos_token_id: int) -> None:
        self.base = Tokenizer.from_file(base_path)
        self.donor = Tokenizer.from_file(donor_path)
        self.eos_token_id = int(eos_token_id)
        self.donor_specials = frozenset(self.donor.get_added_tokens_decoder())
        self._base_specials = frozenset(self.base.get_added_tokens_decoder())
        # How far back a merge can reach: at most one vocabulary token length.
        longest = max((len(token) for token in self.donor.get_vocab()), default=1)
        self.max_token_chars = max(1, int(longest))
        self.window_slack = min(8192, max(256, 8 * self.max_token_chars))

    # -- token bytes -------------------------------------------------------
    def token_bytes(self, token_id: int) -> bytes:
        """Surface bytes for one base token (empty for special tokens)."""
        if token_id in self._base_specials:
            return b""
        token = self.base.id_to_token(int(token_id))
        if token is None:
            raise ValueError(f"unknown base token id {token_id}")
        return bytes(_BYTE_DECODER[ch] for ch in token)

    def char_spans(self, base_ids: list[int]) -> tuple[str, list[int]]:
        """Return the decoded text and the char end of each Ling token.

        A streaming UTF-8 decoder keeps a character split across two tokens in
        one span without re-decoding the whole prefix per token.
        """
        decoder = codecs.getincrementaldecoder("utf-8")("ignore")
        pieces: list[str] = []
        spans: list[int] = []
        total = 0
        for token_id in base_ids:
            piece = decoder.decode(self.token_bytes(int(token_id)))
            if piece:
                pieces.append(piece)
                total += len(piece)
            spans.append(total)
        tail = decoder.decode(b"", final=True)
        if tail:
            pieces.append(tail)
        return "".join(pieces), spans

    def donor_ids_for(self, text: str) -> tuple[list[int], list[int]]:
        enc = self.donor.encode(text, add_special_tokens=False)
        ids = [i if i not in self.donor_specials else self.eos_token_id for i in enc.ids]
        ends = [end for _start, end in enc.offsets]
        return ids, ends

    def align_full(
        self, base_ids: list[int]
    ) -> tuple[list[int], list[int], list[int]]:
        """Return (donor_ids, donor_ends, k) for a whole sequence of Ling ids."""
        text, spans = self.char_spans(base_ids)
        donor_ids, donor_ends = self.donor_ids_for(text)
        k: list[int] = []
        cursor = 0
        for end in spans:
            while cursor < len(donor_ends) and donor_ends[cursor] <= end:
                cursor += 1
            k.append(cursor)
        return donor_ids, donor_ends, k

    def align(self, base_ids: list[int]) -> tuple[list[int], list[int]]:
        """Return (donor_ids, k) for a whole sequence of Ling ids."""
        donor_ids, _ends, k = self.align_full(base_ids)
        return donor_ids, k


class RequestAligner:
    """Per-request alignment that grows with the sequence.

    The request text is the source of truth, but only its tail is re-tokenized:
    on every extension the donor encoding is recomputed from a window that
    starts `window_slack` characters before the previous end.  Donor tokens
    ending before that window cannot change, so their ids and the per-position
    k values before it are kept.  Cost per step is the window plus the new
    text, not the whole prefix.
    """

    def __init__(self, aligner: DonorAligner) -> None:
        self._a = aligner
        self.base_ids: list[int] = []
        self.donor_ids: list[int] = []
        self.k: list[int] = []
        self._parts: list[str] = []
        self._part_ends: list[int] = []
        self._text_len = 0
        self._token_ends: list[int] = []
        self._donor_ends: list[int] = []
        self._decoder = codecs.getincrementaldecoder("utf-8")("ignore")

    def reset(self) -> None:
        self.base_ids = []
        self.donor_ids = []
        self.k = []
        self._parts = []
        self._part_ends = []
        self._text_len = 0
        self._token_ends = []
        self._donor_ends = []
        self._decoder.reset()

    def _text_from(self, start: int) -> str:
        if start >= self._text_len:
            return ""
        idx = bisect.bisect_left(self._part_ends, start + 1)
        part_start = self._part_ends[idx - 1] if idx else 0
        head = self._parts[idx][start - part_start :]
        if idx + 1 >= len(self._parts):
            return head
        return head + "".join(self._parts[idx + 1 :])

    def extend(self, base_ids: list[int]) -> None:
        if not base_ids:
            return
        previous_len = self._text_len
        for token_id in base_ids:
            piece = self._decoder.decode(self._a.token_bytes(int(token_id)))
            if piece:
                self._parts.append(piece)
                self._text_len += len(piece)
                self._part_ends.append(self._text_len)
            self._token_ends.append(self._text_len)
        self.base_ids.extend(int(token_id) for token_id in base_ids)

        # Re-tokenize the tail and splice it into the committed stream at a
        # token boundary both encodings agree on.  Encoding from an arbitrary
        # character can split a pre-token (the regex may prefix a space), so the
        # new stream can disagree for a token or two; everything past a shared
        # boundary is determined by the text alone, so the splice is exact.
        window_start = max(0, previous_len - self._a.window_slack)
        new_ids, new_ends = self._a.donor_ids_for(self._text_from(window_start))
        new_ends = [window_start + end for end in new_ends]

        splice_old = splice_new = -1
        junction_end = -1
        for j, end in enumerate(new_ends):
            i = bisect.bisect_left(self._donor_ends, end)
            if i < len(self._donor_ends) and self._donor_ends[i] == end:
                if self.donor_ids[i] == new_ids[j]:
                    splice_old, splice_new = i, j
                    junction_end = end
                    break

        if junction_end < 0:
            # No shared boundary in the window (should not happen): re-align.
            text, spans = self._a.char_spans(self.base_ids)
            self._token_ends = list(spans)
            ids, ends, self.k = self._a.align_full(self.base_ids)
            self.donor_ids = ids
            self._donor_ends = ends
            return

        self.donor_ids = self.donor_ids[:splice_old] + new_ids[splice_new:]
        self._donor_ends = self._donor_ends[:splice_old] + new_ends[splice_new:]

        first = bisect.bisect_right(self._token_ends, junction_end)
        # New positions have no k yet even when the junction ends at the tail.
        first = min(first, len(self.k))
        for pos in range(first, len(self.base_ids)):
            value = bisect.bisect_right(self._donor_ends, self._token_ends[pos])
            if pos < len(self.k):
                self.k[pos] = value
            else:
                self.k.append(value)

    def ngram_rows(self, start: int, end: int, width: int) -> list[list[int]]:
        """Donor n-gram ids for Ling positions [start, end).

        Column 0 is the token itself (donor id k-1), then k-2, k-3 ... matching
        the donor head layout where each head spans `column` tokens.
        """
        eos = self._a.eos_token_id
        out: list[list[int]] = []
        for pos in range(start, end):
            count = self.k[pos]
            out.append(
                [
                    self.donor_ids[count - 1 - tap] if count - 1 - tap >= 0 else eos
                    for tap in range(width)
                ]
            )
        return out
