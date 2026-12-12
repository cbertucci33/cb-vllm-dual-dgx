# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import vllm.envs as envs

if TYPE_CHECKING:
    from vllm.plugins.endpoint_plugins.interface import EndpointPlugin
    from vllm.tasks import SupportedTask

logger = logging.getLogger(__name__)

# Default plugins group will be loaded in all processes(process0, engine core
# process and worker processes)
DEFAULT_PLUGINS_GROUP = "vllm.general_plugins"
# IO processor plugins group will be loaded in process0 only
IO_PROCESSOR_PLUGINS_GROUP = "vllm.io_processor_plugins"
# Platform plugins group will be loaded in all processes when
# `vllm.platforms.current_platform` is called and the value not initialized,
PLATFORM_PLUGINS_GROUP = "vllm.platform_plugins"
# Stat logger plugins group will be loaded in process0 only when serve vLLM with
# async mode.
STAT_LOGGER_PLUGINS_GROUP = "vllm.stat_logger_plugins"
# Endpoint plugins group is loaded in the API server front end process only.
# Each entry point resolves to a factory returning an `EndpointPlugin`
# (see `vllm/plugins/endpoint_plugins/interface.py`).
ENDPOINT_PLUGINS_GROUP = "vllm.endpoint_plugins"

# General plugins that only make sense for one model family. The loader reads
# the model type of the run and skips a plugin that belongs to another family,
# so a model-specific plugin never patches a process serving something else.
# Plugins not listed here load for every model, as they always have.
GENERAL_PLUGIN_MODEL_FAMILIES: dict[str, tuple[str, ...]] = {
    "ernie": ("ernie5_5_moe",),
}


# make sure one process only loads plugins once
plugins_loaded = False


def model_type_from_path(path: str | None) -> str | None:
    """Best-effort `model_type` of a local checkpoint directory.

    Deliberately cheap: reads `config.json` only, no transformers import and no
    network. A remote id or an unreadable config returns None, which keeps the
    previous load-everything behaviour.
    """
    import json
    import os

    if not path or not os.path.isdir(path):
        return None
    try:
        with open(os.path.join(path, "config.json"), encoding="utf-8") as handle:
            config = json.load(handle)
    except (OSError, ValueError):
        return None
    model_type = config.get("model_type")
    return model_type if isinstance(model_type, str) else None


def load_plugins_by_group(group: str) -> dict[str, Callable[[], Any]]:
    """Load plugins registered under the given entry point group."""
    from importlib.metadata import entry_points

    allowed_plugins = envs.VLLM_PLUGINS

    discovered_plugins = entry_points(group=group)
    if len(discovered_plugins) == 0:
        logger.debug("No plugins for group %s found.", group)
        return {}

    # Check if the only discovered plugin is the default one
    is_default_group = group == DEFAULT_PLUGINS_GROUP
    # Use INFO for non-default groups and DEBUG for the default group
    log_level = logger.debug if is_default_group else logger.info

    log_level("Available plugins for group %s:", group)
    for plugin in discovered_plugins:
        log_level("- %s -> %s", plugin.name, plugin.value)

    if allowed_plugins is None:
        log_level(
            "All plugins in this group will be loaded. "
            "Set `VLLM_PLUGINS` to control which plugins to load."
        )

    plugins = dict[str, Callable[[], Any]]()
    for plugin in discovered_plugins:
        if allowed_plugins is None or plugin.name in allowed_plugins:
            if allowed_plugins is not None:
                log_level("Loading plugin %s", plugin.name)

            try:
                func = plugin.load()
                plugins[plugin.name] = func
            except Exception:
                logger.exception("Failed to load plugin %s", plugin.name)

    return plugins


_general_plugin_funcs: dict[str, Callable[[], Any]] | None = None
_loaded_general_plugins: set[str] = set()


def _load_general_plugins(model_type: str | None, *, finalize: bool) -> None:
    """Run the general plugins that apply, deferring family-scoped ones.

    Processes ask for plugins before the model is known (building the CLI
    parser, importing the model registry). A family-scoped plugin is therefore
    deferred until a caller can name the model, instead of being applied to
    every process in the image. `finalize` marks the last chance: whatever is
    still deferred then runs, so an unknown model keeps the old behaviour.
    """
    global _general_plugin_funcs, plugins_loaded
    if plugins_loaded:
        return
    if _general_plugin_funcs is None:
        _general_plugin_funcs = load_plugins_by_group(DEFAULT_PLUGINS_GROUP)

    deferred: list[str] = []
    for name, func in _general_plugin_funcs.items():
        if name in _loaded_general_plugins:
            continue
        families = GENERAL_PLUGIN_MODEL_FAMILIES.get(name)
        if families is not None:
            if model_type is None:
                if not finalize:
                    deferred.append(name)
                    continue
                logger.info(
                    "Loading general plugin %r without a model type; it "
                    "serves %s",
                    name,
                    families,
                )
            elif not model_type.startswith(families):
                logger.info(
                    "Skipping general plugin %r: it serves %s, this process "
                    "serves %r",
                    name,
                    families,
                    model_type,
                )
                _loaded_general_plugins.add(name)
                continue
        func()
        _loaded_general_plugins.add(name)

    if finalize:
        plugins_loaded = True
    elif deferred:
        logger.debug("Deferred general plugins: %s", deferred)


def load_general_plugins(model_type: str | None = None) -> None:
    """Load the general plugins that apply to the model being served.

    WARNING: plugins can be loaded for multiple times in different
    processes. They should be designed in a way that they can be loaded
    multiple times without causing issues.

    Call this early with the best model type available (None while the model
    is still unknown); family-scoped plugins stay deferred. Call
    `finalize_general_plugins` once the served model is known so the deferred
    ones are decided.
    """
    _load_general_plugins(model_type, finalize=False)


def finalize_general_plugins(model_type: str | None = None) -> None:
    """Last chance to load plugins; loads leftovers when the type is unknown."""
    _load_general_plugins(model_type, finalize=True)


def load_endpoint_plugins(
    supported_tasks: "tuple[SupportedTask, ...] | None" = None,
) -> "list[EndpointPlugin]":
    """Discover, gate and instantiate `vllm.endpoint_plugins` entry points.

    Endpoint plugins add HTTP routes to the API server, so they default to
    not loading. Unlike other plugin groups, a plugin here is only
    considered when it is explicitly named in `VLLM_PLUGINS`. This is a
    stricter posture than `load_plugins_by_group` which "load everything unless
    an allowlist says otherwise". This posture is taken to handle potentially
    larger exposed network surface.

    A discovered plugin is loaded only if both hold:
      - it is named in `VLLM_PLUGINS` (enforced by not calling the loader
        at all when `VLLM_PLUGINS` is unset). Note that `VLLM_PLUGINS=""`
        parses to `[""]`, not `None`, so it is treated as a (non strict)
        allowlist that matches no plugin name, not as "unset".
      - its `required_tasks` is `None` or intersects `supported_tasks`.

    Args:
        supported_tasks: Tasks the server supports. `None` means no plugin
            with a non `None` `required_tasks` will be loaded.

    Returns:
        Instantiated plugins that passed gating in discovery order.

    """
    from importlib.metadata import entry_points

    if envs.VLLM_PLUGINS is None:
        discovered = entry_points(group=ENDPOINT_PLUGINS_GROUP)
        if discovered:
            logger.warning(
                "Found endpoint plugin(s) %s but VLLM_PLUGINS is not set. "
                "Endpoint plugins add HTTP routes and must be explicitly "
                "allowlisted via VLLM_PLUGINS to be loaded.",
                [p.name for p in discovered],
            )
        return []

    factories = load_plugins_by_group(ENDPOINT_PLUGINS_GROUP)

    endpoint_plugins: list[EndpointPlugin] = []
    for name, factory in factories.items():
        try:
            plugin = factory()
        except Exception:
            logger.exception("Failed to instantiate endpoint plugin %s", name)
            continue

        required_tasks = plugin.required_tasks
        if required_tasks is not None and (
            supported_tasks is None or not set(required_tasks) & set(supported_tasks)
        ):
            logger.info(
                "Skipping endpoint plugin %s: requires one of tasks %s, "
                "server supports %s",
                name,
                required_tasks,
                supported_tasks,
            )
            continue

        logger.info("Loaded endpoint plugin %s", name)
        endpoint_plugins.append(plugin)

    return endpoint_plugins
