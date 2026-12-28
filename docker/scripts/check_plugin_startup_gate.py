#!/usr/bin/env python3
"""Startup/serialization gate for all installed vLLM plugins.

Run inside the serving image (GPU not required):
    python docker/scripts/check_plugin_startup_gate.py

Covers the startup paths the architecture gate did not:
- every model plugin resolves its model class and reports active after
  load_general_plugins();
- the draft hf_overrides callable produced by compose_draft_hf_overrides()
  survives pickle round-trip and execution in a fresh process (worker spawn),
  for both the no-override and dict-override paths;
- plugin-provided HF/quant config classes survive pickle round-trip;
- a plugin that patches the draft-config override keeps its own callable,
  instead of silently falling back to stock vLLM in the spawned process;
- the EXL3 quant plugin registers and installs its compatibility hooks.
"""

import json
import os
import subprocess
import sys

PACK_TEXT_CONFIG = {
    "hybrid_layer_pattern": "M-",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "vocab_size": 128,
    "gdp_n_qk_heads": 2,
    "gdp_n_v_heads": 2,
    "gdp_qk_head_dim": 32,
    "gdp_v_head_dim": 32,
    "wide_residual_num_streams": 1,
    "wide_residual_max_forget": 0.5,
    "moe_num_experts": 2,
    "moe_num_experts_per_tok": 1,
    "moe_expert_hidden_dim": 64,
    "moe_expert_latent_dim": 32,
}

MODEL_PLUGINS = {
    "vllm_mistral5": {
        "arch": "Mistral5ForConditionalGeneration",
        "types": ["mistral5", "mistral5_mtp"],
        "hook_module": "vllm_mistral5.",
        "active": ("vllm_mistral5.patches", "_APPLIED"),
        "call": "mistral5_mtp",
    },
    "vllm_glm5next_fix": {
        "arch": "Glm5NextForConditionalGeneration",
        "types": ["glm5_next", "glm5_next_text", "glm5next"],
        "hook_module": None,
        "active": ("vllm_glm5next_fix.patch", "_APPLIED"),
        "call": "generic",
    },
    "vllm_hy4_flash": {
        "arch": "HYV4FlashForCausalLM",
        "types": ["hy_v4_flash", "hy_v4_flash_vl"],
        "hook_module": None,
        "active": ("vllm_hy4_flash.patch", "_APPLIED"),
        "call": "generic",
    },
    "vllm_ling_3_2_air": {
        "arch": "BailingMoeV3ForCausalLM",
        "types": ["bailing_moe_v3", "bailing_moe_v3_vl"],
        "hook_module": None,
        "active": ("vllm_ling_3_2_air.patch", "_APPLIED"),
        "call": "generic",
    },
    "vllm_ernie": {
        "arch": "Ernie5_5_MoeForCausalLM",
        "types": ["ernie5_5_moe", "ernie5_5_moe_mtp"],
        "hook_module": "vllm_ernie.",
        "active": ("vllm_ernie.models.ernie5_5.patches", "_applied"),
        "call": "ernie5",
    },
}

CONFIG_CLASSES = [
    ("vllm_mistral5.config", "Mistral5Config", {}),
    (
        "vllm_mistral5.pack_config",
        "Mistral5PackConfig",
        {"text_config": PACK_TEXT_CONFIG},
    ),
    (
        "vllm_ernie.models.ernie5_5.config",
        "Ernie5_5Config",
        {
            "num_hidden_layers": 2,
            "compress_ratios": [128, 0],
            "num_nextn_predict_layers": 1,
        },
    ),
    (
        "vllm_exl3.exl3",
        "Exl3Config",
        {
            "bits": 3.5,
            "codebook": "mul1",
            "layer_bits": {"0": 3},
            "non_routed_exl3": {
                "layers": {"model.layers.0.mlp.w1": {"bits": 4}},
                "codebook": "mul1",
            },
        },
    ),
]

_MAIN = r"""
import base64
import importlib
import os
import pickle

from vllm.plugins import load_general_plugins

load_general_plugins()

active_mod, active_attr = os.environ["GATE_ACTIVE"].split(":", 1)
module = importlib.import_module(active_mod)
if getattr(module, active_attr, False) is not True:
    import sys as _sys

    print("GATE_FAIL plugin not active", active_mod, active_attr, file=_sys.stderr)
    raise SystemExit(1)

from vllm.model_executor.models.registry import ModelRegistry

arch = os.environ["GATE_ARCH"]
cls = ModelRegistry._try_load_model_cls(arch)
if cls is None:
    import sys as _sys

    print("GATE_FAIL model class missing:", arch, file=_sys.stderr)
    raise SystemExit(1)
print("MODEL_CLASS", cls.__module__, cls.__name__)

from vllm.config.speculative import SpeculativeConfig

p = SpeculativeConfig.compose_draft_hf_overrides(None)
print("HOOK_MODULE", p.func.__module__)
print("PICKLE_B64", base64.b64encode(pickle.dumps(p)).decode())
p_dict = SpeculativeConfig.compose_draft_hf_overrides({"rope_theta": 4321.0})
print("PICKLE_DICT_B64", base64.b64encode(pickle.dumps(p_dict)).decode())
"""

_UNPICKLE = r"""
import base64
import pickle
import sys

from transformers import PretrainedConfig

p = pickle.loads(base64.b64decode(sys.argv[1]))
kind = sys.argv[2]
mode = sys.argv[3]
label = sys.argv[4]
registered = mode == "registered"
if registered:
    from vllm.plugins import load_general_plugins

    load_general_plugins()


def make_cfg():
    if kind == "mistral5_mtp":
        from vllm_mistral5.config import Mistral5Config

        cfg = Mistral5Config()
        cfg.model_type = "mistral5"
        cfg.architectures = ["Mistral5ForCausalLM"]
        cfg.mtp_config = {
            "n_layers": 1,
            "depth": 1,
            "is_moe": False,
            "norm_strategy": "eagle",
        }
        return cfg
    if kind == "ernie5":
        from vllm_ernie.models.ernie5_5.config import Ernie5_5Config

        cfg = Ernie5_5Config(
            num_hidden_layers=2,
            compress_ratios=[128, 0],
            num_nextn_predict_layers=1,
        )
        cfg.architectures = ["Ernie5_5_MoeForCausalLM"]
        return cfg
    return PretrainedConfig(
        model_type="llama", architectures=["LlamaForCausalLM"]
    )


out = p(make_cfg())
model_type = getattr(out, "model_type", None)
if label == "dict" and getattr(out, "rope_theta", None) != 4321.0:
    raise SystemExit(
        f"dict override not applied: rope_theta={getattr(out, 'rope_theta', None)!r}"
    )
if registered or label == "none":
    if kind == "mistral5_mtp" and model_type != "mistral5_mtp":
        raise SystemExit(f"bad mistral5 override result: {model_type!r}")
    if kind == "ernie5" and model_type != "ernie5_5_moe_mtp":
        raise SystemExit(f"bad ernie5 override result: {model_type!r}")
print("CALL_OK", label, mode, model_type)
"""

_CONFIG_MAIN = r"""
import base64
import importlib
import json
import pickle
import sys

modname, attr = sys.argv[1], sys.argv[2]
kwargs = json.loads(sys.argv[3])
cls = getattr(importlib.import_module(modname), attr)
inst = cls(**kwargs)
print("CONFIG_PICKLE_B64", base64.b64encode(pickle.dumps(inst)).decode())
"""

_CONFIG_UNPICKLE = r"""
import base64
import pickle
import sys

obj = pickle.loads(base64.b64decode(sys.argv[1]))
print("CONFIG_TYPE", type(obj).__module__, type(obj).__qualname__)
"""

_EXL3_MAIN = r"""
from vllm.plugins import load_general_plugins

load_general_plugins()

from vllm.model_executor.layers.quantization import QUANTIZATION_METHODS

import vllm_exl3.exl3 as exl3

if "exl3" not in QUANTIZATION_METHODS:
    raise SystemExit("exl3 quantization method not registered")
if not getattr(
    exl3.Exl3LinearMethod._make_weight_loader,
    "_glm5next_instrumented",
    False,
):
    raise SystemExit("exl3 compat loader hook not installed")
if not getattr(
    exl3.apply_exl3_fused_moe,
    "_glm5next_physical_k_tuple_fixed",
    False,
):
    raise SystemExit("exl3 compat physical K hook not installed")
if not getattr(
    exl3.Exl3MoEMethod.create_weights,
    "_glm5next_prescan_offset_fixed",
    False,
):
    raise SystemExit("exl3 compat prescan offset hook not installed")
print("EXL3_OK")
"""


def _clean_env() -> dict:
    env = dict(os.environ)
    env.pop("VLLM_SERVED_ARCH_INFO", None)
    return env


def _run(code: str, env: dict, *args: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", code, *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _line(out: str, prefix: str) -> str | None:
    for line in out.splitlines():
        if line.startswith(prefix + " "):
            return line.split(" ", 1)[1].strip()
    return None


def check_model_plugins() -> bool:
    ok = True
    for name, spec in MODEL_PLUGINS.items():
        env = _clean_env()
        env["GATE_ARCH"] = spec["arch"]
        env["GATE_ACTIVE"] = ":".join(spec["active"])
        env["VLLM_SERVED_ARCH_INFO"] = json.dumps(
            {
                "model_types": spec["types"],
                "architectures": [spec["arch"]],
            }
        )
        rc, out, err = _run(_MAIN, env)
        if rc != 0:
            ok = False
            print(f"FAIL {name} startup: rc={rc} {err[-500:]}")
            continue
        blobs = [
            _line(out, "PICKLE_B64"),
            _line(out, "PICKLE_DICT_B64"),
        ]
        if any(blob is None for blob in blobs):
            ok = False
            print(f"FAIL {name} no pickle output: {out[-500:]}")
            continue
        module = _line(out, "HOOK_MODULE") or ""
        expected = spec["hook_module"]
        if expected is None:
            if module != "vllm.config.speculative":
                ok = False
                print(f"FAIL {name} unexpected hook module {module!r}")
        elif not module.startswith(expected):
            ok = False
            print(
                f"FAIL {name} hook fell back to {module!r}, expected {expected}*"
            )
        for label, blob in zip(("none", "dict"), blobs):
            modes = ("unregistered", "registered")
            for mode in modes:
                child_env = _clean_env()
                if mode == "registered":
                    child_env["VLLM_SERVED_ARCH_INFO"] = env[
                        "VLLM_SERVED_ARCH_INFO"
                    ]
                rc, out2, err2 = _run(
                    _UNPICKLE,
                    child_env,
                    blob or "",
                    spec["call"],
                    mode,
                    label,
                )
                if rc != 0:
                    ok = False
                    print(
                        f"FAIL {name} [{label}/{mode}] unpickle/call: rc={rc} "
                        f"{out2[-300:]}{err2[-500:]}"
                    )
                    continue
                print(
                    f"ok   {name} [{label}/{mode}] draft override pickle+call"
                )
    return ok


def check_config_classes() -> bool:
    ok = True
    for modname, attr, kwargs in CONFIG_CLASSES:
        env = _clean_env()
        rc, out, err = _run(
            _CONFIG_MAIN,
            env,
            modname,
            attr,
            json.dumps(kwargs),
        )
        if rc != 0:
            ok = False
            print(f"FAIL config {modname}:{attr}: rc={rc} {err[-500:]}")
            continue
        blob = _line(out, "CONFIG_PICKLE_B64")
        if blob is None:
            ok = False
            print(f"FAIL config {modname}:{attr}: no output {out[-300:]}")
            continue
        rc, out2, err2 = _run(_CONFIG_UNPICKLE, env, blob)
        if rc != 0:
            ok = False
            print(f"FAIL config {modname}:{attr} unpickle: {err2[-500:]}")
            continue
        kind = _line(out2, "CONFIG_TYPE") or ""
        if kind != f"{modname} {attr}":
            ok = False
            print(
                f"FAIL config {modname}:{attr} resolved to {kind!r}"
            )
        else:
            print(f"ok   config {modname}:{attr} instance pickle")
    return ok


def check_exl3_startup() -> bool:
    rc, out, err = _run(_EXL3_MAIN, _clean_env())
    if rc != 0 or "EXL3_OK" not in out:
        print(f"FAIL vllm_exl3 register: rc={rc} {err[-500:]}")
        return False
    print("ok   vllm_exl3 register + compat")
    return True


def main() -> int:
    ok = check_model_plugins()
    ok = check_config_classes() and ok
    ok = check_exl3_startup() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
