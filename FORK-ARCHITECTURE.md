# Fork architecture rules (non-negotiable)

Applies to every change on this repository.

## Layers

- **Core** = upstream vLLM + `docker/patches/eugr` updates only.
  Nothing model-specific or quantization-specific lives in core.

- **Plugins** live under `docker/plugins/` and ship through
  `vllm.general_plugins` entry points.
  - **Quants**: `vllm_exl3`, fp4 local (nvidia), fitq (planned).
  - **Model families**: Hy4 Flash, Ling 3.2 Air, Mistral 5 (Nano/Flash),
    GLM 5.3 Flash, Ernie 5.5 Flash, Qwen 3.5 Flash Next, Qwen 4.

## Rules

1. **One plugin per architecture, activated only for that architecture.**
   A model plugin's `register()` must detect the served architecture first
   (see `_arch_gate.py` in each model plugin) and do nothing when the
   served model is not its own. No model plugin may change behaviour for
   another model.
2. **No cross-model dependencies.** A model architecture must never need
   another model-family plugin to work. Shared fixes belong in the matching
   quant plugin (for EXL3: `vllm_exl3`) or in core/eugr updates.
3. **EXL3 logic lives in `vllm_exl3`.** All EXL3 quantization, loading,
   compatibility and formatting rules stay in the quant plugin. A model
   plugin may carry EXL3 handling only when it is specific to that one
   architecture, and it must be gated to that architecture's config.
4. **Guarded shared hooks only.** Any wrapper on a shared vLLM module/class
   must pass through untouched for every other architecture/quant config.
   New shared-class wrapping from a model plugin requires a peer review.
5. **Dynamic activation.** Add new model/quant capability as its own plugin
   with:
   - package + `vllm.general_plugins` entry point,
   - architecture detection gate,
   - Dockerfile install line,
   - import smoke test,
   - row in the fork inventory (`FORK-AREAS`),
   - isolation check (`docker/scripts/check_plugin_architecture_gate.py`).

## Checklist before any model launch or image build

- `python docker/scripts/check_plugin_architecture_gate.py` passes.
- `python docker/scripts/check_plugin_startup_gate.py` passes (model class
  resolution, plugin config class pickling, draft-override pickling in a fresh
  process for every plugin).
- All model plugins register cleanly when each is gated off. (Five model plugins + the EXL3 quant plugin.)
- No model-family plugin imports/patch hooks for another family.
- EXL3 changes are in `vllm_exl3` (or explicitly architecture-gated in the
  owning model plugin).
- No internal project, host, or infrastructure references in tracked files.

## Review gates (hard-won lessons from prior PR blockers)

Check every change against these; each maps to a real blocker we shipped before:

- **Backend/architecture guards.** A field or kernel that exists for one backend/arch must be guarded so other targets still compile and stay unchanged. Model/quant behavior is gated per architecture; platform checks use `current_platform`/capability helpers.
- **Scope caps, not global caps.** Never lift/change a limit or default for one mode globally (e.g. context/KV caps): scope it to the paged/quant/config path that needs it so unrelated models do not OOM or regress.
- **Numeric safety and bounds.** Widen before multiplying (`size_t`/`int64`), assert slice/shape bounds explicitly, and never silently truncate fractional/64-bit values with `int()` (half-K EXL3 bug). Check the full code path, not just the throwing line.
- **State, cache and graph validity.** Cache keys include device, shape, dtype, quant config and token/slot bounds; invalidate on change. A capture-only gate must not disable replay of an already-captured graph; verify host/device state agrees (e.g. stale bound pointers after reallocation).
- **Rank/process symmetry.** TP ranks and spawned workers must load the same config and apply the same plugins/patches; test gate/env propagation. A skipped load on one rank is a correctness bug.
- **Pickle/worker-spawn boundaries.** Any plugin callable or class reachable from VllmConfig/ModelConfig/SpeculativeConfig must be importable at module level and survive a fresh-process pickle round-trip. A local closure fails worker spawn (`Can't pickle local object`); spoofing `__module__`/`__qualname__` to a stock vLLM path silently drops the plugin behavior in the spawned process. Cover all plugins in the startup gate.
- **Test hygiene.** Self-contained tests only — no hardcoded local absolute or temp paths, no un-wired scratch files. Tests cover positive, negative and unknown cases and run in the image/gate script.
- **Small independently green changes.** Each plugin/change builds and passes on the current base alone; rebase before push; no stacking a fix on an unreviewed branch; remove dead/duplicate code rather than leaving a stale copy.
- **Perf checks for spec/batch changes.** Any change to speculative/batch limits needs a quick before/after throughput check at the affected shapes (e.g. c=2/c=4).
