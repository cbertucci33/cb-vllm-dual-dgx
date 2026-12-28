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
    if "serve" not in argv:
        return None
    start = argv.index("serve") + 1
    candidates: list[str] = []
    expect_model = False
    for token in argv[start:]:
        if expect_model:
            candidates.append(token)
            expect_model = False
            continue
        if token in ("--model", "--model-path"):
            expect_model = True
            continue
        if token.startswith("--model="):
            candidates.append(token.split("=", 1)[1])
            continue
        if token.startswith("-"):
            continue
        candidates.append(token)
    for cand in candidates:
        path = Path(cand)
        if path.is_dir() and (
            (path / "config.json").is_file() or (path / "params.json").is_file()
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


def serving_info() -> dict[str, list[str]] | None:
    raw = os.environ.get(_ENV_KEY)
    if raw:
        try:
            return json.loads(raw)
        except Exception:
            pass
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

