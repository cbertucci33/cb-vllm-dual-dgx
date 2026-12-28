# SPDX-License-Identifier: Apache-2.0
"""Gate a model plugin on the architecture actually being served.

Entry points run in every vLLM process.  The API/CLI process sees the
serving arguments, so we read the model path from there, inspect its config,
and cache the architecture markers in the environment for spawned
engine/worker processes.  When no model path can be determined (tests,
library use) callers get None and keep their guarded behaviour.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_ENV_KEY = "VLLM_SERVED_ARCH_INFO"


def _model_path_from_argv() -> str | None:
    argv = list(sys.argv)
    candidates: list[str] = []
    for i, token in enumerate(argv):
        if token in ("--model", "--model-path") and i + 1 < len(argv):
            candidates.append(argv[i + 1])
        elif token.startswith("--model=") or token.startswith("--model-path="):
            candidates.append(token.split("=", 1)[1])
        elif not token.startswith("-") and i > 0:
            candidates.append(token)
    for cand in candidates:
        path = Path(cand)
        if path.is_dir() and (
            (path / "config.json").is_file()
            or (path / "params.json").is_file()
        ):
            return str(path)
    return None


def _read_markers(model_path: str) -> dict[str, list[str]] | None:
    root = Path(model_path)
    model_types: list[str] = []
    architectures: list[str] = []
    cfg_path = root / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text())
        except Exception:
            cfg = {}
        if isinstance(cfg, dict):
            for key in ("model_type",):
                if isinstance(cfg.get(key), str):
                    model_types.append(cfg[key])
            for arch in cfg.get("architectures") or []:
                if isinstance(arch, str):
                    architectures.append(arch)
            text_cfg = cfg.get("text_config")
            if isinstance(text_cfg, dict):
                if isinstance(text_cfg.get("model_type"), str):
                    model_types.append(text_cfg["model_type"])
                for arch in text_cfg.get("architectures") or []:
                    if isinstance(arch, str):
                        architectures.append(arch)
    params_path = root / "params.json"
    if params_path.is_file():
        try:
            params = json.loads(params_path.read_text())
        except Exception:
            params = {}
        if (
            isinstance(params, dict)
            and params.get("hybrid_layer_pattern")
            and params.get("gdp")
        ):
            model_types.append("mistral5")
    if not model_types and not architectures:
        return None
    return {"model_types": model_types, "architectures": architectures}


def _markers_from_vllm_config() -> dict[str, list[str]] | None:
    try:
        from vllm.config import get_current_vllm_config_or_none

        cfg = get_current_vllm_config_or_none()
        if cfg is None or getattr(cfg, "model_config", None) is None:
            return None
        hf = cfg.model_config.hf_config
        types: list[str] = []
        archs: list[str] = []
        for target in (hf, getattr(hf, "text_config", None)):
            if target is None:
                continue
            mt = getattr(target, "model_type", None)
            if isinstance(mt, str):
                types.append(mt)
            for arch in getattr(target, "architectures", None) or []:
                if isinstance(arch, str):
                    archs.append(arch)
        if not types and not archs:
            return None
        return {"model_types": types, "architectures": archs}
    except Exception:
        return None


def serving_info() -> dict[str, list[str]] | None:
    raw = os.environ.get(_ENV_KEY)
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
    info = _markers_from_vllm_config()
    if info is not None:
        os.environ[_ENV_KEY] = json.dumps(info)
        return info
    model_path = _model_path_from_argv()
    info = _read_markers(model_path) if model_path else None
    if info is not None:
        os.environ[_ENV_KEY] = json.dumps(info)
    return info


def is_served_architecture(model_types=(), arch_prefixes=()) -> bool | None:
    """True/False when the served model is known, else None (unknown)."""
    info = serving_info()
    if info is None:
        return None
    types = {str(x).lower() for x in info.get("model_types", [])}
    archs = [str(x).lower() for x in info.get("architectures", [])]
    if any(t.lower() in types for t in model_types):
        return True
    for prefix in arch_prefixes:
        low = prefix.lower()
        if any(a.startswith(low) for a in archs):
            return True
    return False

