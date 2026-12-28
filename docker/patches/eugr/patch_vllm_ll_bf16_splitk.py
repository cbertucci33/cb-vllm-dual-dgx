#!/usr/bin/env python3
"""Replace the Cute-DSL split-K BF16 kernel with the fixed upstream-synced version.

Synchronous barrier fix + named-barrier MMA reduction; generic kernel fix
(spark-vllm-docker eugr update, applies to all architectures).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

TARGET_REL = Path(
    "vllm/model_executor/kernels/linear/cute_dsl/_ll_bf16_splitk.py"
)


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    target = root / TARGET_REL
    src = Path(__file__).with_name("_fixed_ll_bf16_splitk.py")
    if not target.is_file():
        raise SystemExit(f"patch_vllm_ll_bf16_splitk: missing {target}")
    if target.read_text() == src.read_text():
        print("ll_bf16_splitk already fixed")
        return
    shutil.copyfile(src, target)
    print("patched", target)


if __name__ == "__main__":
    main()

