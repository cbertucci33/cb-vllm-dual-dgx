#!/usr/bin/env python3
"""Verify model plugins are architecture-gated (positive, foreign, unknown).

Run inside the serving image (GPU not required; imports vllm):
    python docker/scripts/check_plugin_architecture_gate.py
"""

import json
import os
import subprocess
import sys

PLUGINS = {
    "vllm_mistral5": (
        {"model_types": ["mistral5"], "architectures": ["Mistral5ForCausalLM"]},
        (
            "from vllm_mistral5 import register; register(); "
            "import vllm_mistral5.patches as p; "
            "print('PATCHED', getattr(p, '_APPLIED', False))"
        ),
    ),
    "vllm_glm5next_fix": (
        {
            "model_types": ["glm5_next"],
            "architectures": ["Glm5NextForConditionalGeneration"],
        },
        (
            "from vllm_glm5next_fix import register; register(); "
            "import vllm_glm5next_fix.patch as p; "
            "print('PATCHED', getattr(p, '_APPLIED', False))"
        ),
    ),
    "vllm_hy4_flash": (
        {"model_types": ["hy_v4_flash"], "architectures": ["HYV4FlashForCausalLM"]},
        (
            "from vllm_hy4_flash import register; register(); "
            "import vllm_hy4_flash.patch as p; "
            "print('PATCHED', getattr(p, '_APPLIED', False))"
        ),
    ),
    "vllm_ling_3_2_air": (
        {
            "model_types": ["bailing_moe_v3"],
            "architectures": ["BailingMoeV3ForCausalLM"],
        },
        (
            "from vllm_ling_3_2_air import register; register(); "
            "import vllm_ling_3_2_air.patch as p; "
            "print('PATCHED', getattr(p, '_APPLIED', False))"
        ),
    ),
    "vllm_ernie": (
        {
            "model_types": ["ernie5_5_moe"],
            "architectures": ["Ernie5_5_MoeForCausalLM"],
        },
        (
            "from vllm_ernie import register; register(); "
            "from vllm_ernie.models.ernie5_5 import patches as p; "
            "print('PATCHED', getattr(p, '_applied', False))"
        ),
    ),
}
FOREIGN = json.dumps(
    {"model_types": ["qwen4_moe"], "architectures": ["Qwen4ForConditionalGeneration"]}
)


def run(code: str, env_value: str | None) -> tuple[int, str, str]:
    env = dict(os.environ)
    if env_value is None:
        env.pop("VLLM_SERVED_ARCH_INFO", None)
    else:
        env["VLLM_SERVED_ARCH_INFO"] = env_value
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    return proc.returncode, proc.stdout, proc.stderr


def check_argv_detection() -> bool:
    import importlib
    import tempfile
    from pathlib import Path

    ok = True
    gates = (
        "vllm_mistral5._arch_gate",
        "vllm_glm5next_fix._arch_gate",
        "vllm_ernie._arch_gate",
        "vllm_hy4_flash._arch_gate",
        "vllm_ling_3_2_air._arch_gate",
    )
    for modname in gates:
        mod = importlib.import_module(modname)
        with tempfile.TemporaryDirectory() as td:
            Path(td, "config.json").write_text(
                '{"model_type": "qwen4_moe", '
                '"architectures": ["Qwen4ForConditionalGeneration"]}'
            )
            saved_argv = sys.argv
            saved_env = os.environ.pop("VLLM_SERVED_ARCH_INFO", None)
            try:
                sys.argv = ["vllm", "serve", td]
                info = mod.serving_info()
                if not info or "qwen4_moe" not in info.get("model_types", []):
                    ok = False
                    print(f"FAIL {modname} argv detection: {info!r}")
                elif not os.environ.get("VLLM_SERVED_ARCH_INFO"):
                    ok = False
                    print(f"FAIL {modname} did not cache env")
                else:
                    print(f"ok   {modname} argv detection")
            finally:
                sys.argv = saved_argv
                os.environ.pop("VLLM_SERVED_ARCH_INFO", None)
                if saved_env is not None:
                    os.environ["VLLM_SERVED_ARCH_INFO"] = saved_env
    return ok


def main() -> int:
    ok = check_argv_detection()
    for name, (markers, code) in PLUGINS.items():
        for label, env_value, expect in (
            ("foreign", FOREIGN, "PATCHED False"),
            ("own", json.dumps(markers), "PATCHED True"),
            ("unknown", None, "PATCHED False"),
        ):
            rc, out, err = run(code, env_value)
            last = (out.strip().splitlines() or [""])[-1]
            if rc != 0 or last != expect:
                ok = False
                print(
                    f"FAIL {name} [{label}]: rc={rc} last={last!r} "
                    f"err={err[-400:]}"
                )
            else:
                print(f"ok   {name} [{label}]")
    # env propagation to spawned child
    rc, out, _ = run(
        "import os; print(os.environ.get('VLLM_SERVED_ARCH_INFO'))",
        json.dumps({"model_types": ["x"], "architectures": []}),
    )
    expected = json.dumps({"model_types": ["x"], "architectures": []})
    if rc != 0 or out.strip() != expected:
        ok = False
        print("FAIL env propagation")
    else:
        print("ok   env propagation")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

