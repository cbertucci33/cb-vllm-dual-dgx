"""EXL3 checkpoint manifest parsing.

An EXL3 checkpoint ships quantization_config.json with a tensor_storage map.
Keys are checkpoint module prefixes; values hold stored_tensors: the concrete
tensor names that back that module.

Quantized entries carry four tensors: trellis (int16, [k/16, n/16, 16*K]),
suh (fp16, [in]), svh (fp16, [out]) and exactly one codebook scalar
(mul1 or mcg, int32, shape []). Everything else is a pass-through tensor
(embeddings, norms, router weights) that this backend must leave alone.

Classification is by tensor suffix, not by a format flag: exllamav3 writes no
quant_format field, and older manifests that carried one still parse.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

MANIFEST_NAME = "quantization_config.json"

_CODEBOOKS = ("mul1", "mcg")
_REQUIRED = ("trellis", "suh", "svh")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str
    n_bytes: int


@dataclass(frozen=True)
class ModuleEntry:
    prefix: str
    tensors: dict[str, TensorSpec]
    roles: dict[str, str]
    codebook: str | None

    @property
    def is_quantized(self) -> bool:
        return "trellis" in self.roles

    def tensor(self, role: str) -> TensorSpec | None:
        name = self.roles.get(role)
        return self.tensors.get(name) if name else None


@dataclass
class Manifest:
    model_dir: Path
    bits: float | None
    head_bits: int | None
    vision_bits: int | None
    codebook: str | None
    entries: dict[str, ModuleEntry] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.entries)

    def quantized(self) -> Iterator[ModuleEntry]:
        return (e for e in self.entries.values() if e.is_quantized)

    def resolve(self, prefix: str) -> ModuleEntry | None:
        for candidate in self._candidates(prefix):
            entry = self.entries.get(candidate)
            if entry is not None:
                return entry
        return None

    @staticmethod
    def _candidates(prefix: str) -> Iterator[str]:
        seen: set[str] = set()

        def emit(value: str):
            if value and value not in seen:
                seen.add(value)
                return value
            return None

        first = emit(prefix)
        if first:
            yield first
        if prefix.startswith("model."):
            alt = emit(prefix[len("model."):])
        else:
            alt = emit("model." + prefix)
        if alt:
            yield alt

        parts = prefix.split(".")
        for removable in ("model", "language_model"):
            for idx in range(len(parts) - 1):
                if parts[idx] != removable:
                    continue
                collapsed = ".".join(parts[:idx] + parts[idx + 1:])
                for value in (collapsed, "model." + collapsed):
                    got = emit(value)
                    if got:
                        yield got
                if collapsed.startswith("model."):
                    got = emit(collapsed[len("model."):])
                    if got:
                        yield got


def _roles(names: list[str]) -> tuple[dict[str, str], str | None]:
    roles: dict[str, str] = {}
    codebook: str | None = None
    for name in names:
        suffix = name.rsplit(".", 1)[-1]
        if suffix in _REQUIRED:
            roles[suffix] = name
        elif suffix in _CODEBOOKS:
            if codebook is not None:
                raise ManifestError("both " + codebook + " and " + suffix + " in " + name)
            codebook = suffix
            roles[suffix] = name
    return roles, codebook


def load(model_dir: str | Path) -> Manifest:
    model_dir = Path(model_dir)
    path = model_dir / MANIFEST_NAME
    if not path.is_file():
        raise ManifestError("no " + MANIFEST_NAME + " in " + str(model_dir))
    raw = json.loads(path.read_text())
    storage = raw.get("tensor_storage")
    if not isinstance(storage, dict) or not storage:
        raise ManifestError(str(path) + " has no tensor_storage entries")

    manifest = Manifest(
        model_dir=model_dir,
        bits=raw.get("bits"),
        head_bits=raw.get("head_bits"),
        vision_bits=raw.get("vision_bits"),
        codebook=raw.get("codebook"),
    )

    for prefix, body in storage.items():
        stored = (body or {}).get("stored_tensors") or {}
        if not stored:
            continue
        specs: dict[str, TensorSpec] = {}
        for name, info in stored.items():
            shape = info.get("shape") or []
            specs[name] = TensorSpec(
                name=name,
                shape=tuple(int(x) for x in shape),
                dtype=str(info.get("dtype", "")),
                n_bytes=int(info.get("n_bytes") or 0),
            )
        roles, codebook = _roles(list(specs))
        if "trellis" in roles and not {"suh", "svh"} <= set(roles):
            raise ManifestError(prefix + ": quantized entry missing suh/svh")
        manifest.entries[prefix] = ModuleEntry(
            prefix=prefix, tensors=specs, roles=roles, codebook=codebook
        )

    return manifest
