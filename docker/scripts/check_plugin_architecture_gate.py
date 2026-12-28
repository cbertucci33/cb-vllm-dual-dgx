#!/usr/bin/env python3
"""Verify model plugins are architecture-gated: a foreign served arch must
leave them completely inactive.

Run inside the serving image with a GPU (imports vllm):
    python docker/scripts/check_plugin_architecture_gate.py
"""

import json
import os
import subprocess
import sys

FOREIGN = json.dumps(
    {
        "model_types": ["qwen4_moe"],
        "architectures": ["Qwen4ForConditionalGeneration"],
    }
)

CASES = [
    (
        "vllm_mistral5",
        (
            "from vllm_mistral5 import register; register(); "
            "import vllm_mistral5.patches as p; "
            "print('PATCHED', getattr(p, '_APPLIED', False))"
        ),
    ),
    (
        "vllm_glm5next_fix",
        (
            "from vllm_glm5next_fix import register; register(); "
            "import vllm_glm5next_fix.patch as p; "
            "print('PATCHED', getattr(p, '_APPLIED', False))"
        ),
    ),
    (
        "vllm_ernie",
        (
            "from vllm_ernie import register; register(); "
            "from vllm_ernie.models.ernie5_5 import patches as p; "
            "print('PATCHED', getattr(p, '_applied', False))"
        ),
    ),
]


def main() -> int:
    ok = True
    for name, code in CASES:
        env = dict(os.environ)
        env["VLLM_SERVED_ARCH_INFO"] = FOREIGN
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        last = (proc.stdout.strip().splitlines() or [""])[-1]
        if proc.returncode != 0 or last != "PATCHED False":
            ok = False
            print(
                f"FAIL {name}: rc={proc.returncode} "
                f"out={proc.stdout[-300:]} err={proc.stderr[-500:]}"
            )
        else:
            print(f"ok   {name}: inactive for foreign architecture")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

