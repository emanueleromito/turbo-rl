"""Every vLLM internal the engine reaches, in one place, checked when the engine starts.

turbo-rl drives vLLM's in-process engine below its public API (see `engine/vllm.py` for the
source of each path). Those paths move between vLLM versions. This module names them once, so an
upgrade means editing one table, and a moved path stops the run at start with the path's name
instead of failing mid-run with an AttributeError.
"""

from __future__ import annotations

import os
import warnings
from importlib import metadata

PINNED = "0.35.0"
ANY_VERSION_ENV = "TURBO_RL_VLLM_ANY_VERSION"  # "1": run on another vLLM after probing it

# name -> attribute path from the `LLM` object (vLLM 0.35.0)
PATHS = {
    "scheduler": "llm_engine.engine_core.engine_core.scheduler",
    "request_states": "llm_engine.output_processor.request_states",
    "model": "llm_engine.model_executor.driver_worker.model_runner.model",
}
# attributes each object must have
NEEDS = {
    "scheduler": ("running", "requests"),
    "llm_engine": ("step", "abort_request", "has_unfinished_requests", "add_lora", "remove_lora"),
    "llm": ("enqueue", "reset_prefix_cache"),
    "model": ("load_weights",),
}


class VLLMCompatError(RuntimeError):
    """The installed vLLM is not one the engine can use."""

    pass


def installed_version() -> str | None:
    """The installed vLLM version, or None."""
    try:
        return metadata.version("vllm")
    except metadata.PackageNotFoundError:
        return None


def check_version(version: str | None = None) -> None:
    """Stop on a vLLM other than the pinned one, unless TURBO_RL_VLLM_ANY_VERSION=1."""
    version = installed_version() if version is None else version
    if version == PINNED:
        return
    if os.environ.get(ANY_VERSION_ENV) == "1":
        warnings.warn(f"vLLM {version} is not the tested {PINNED}; the engine's internal paths "
                      "are probed at start, but sampling and log-probabilities are not")
        return
    raise VLLMCompatError(
        f"vLLM {version} installed, turbo-rl is tested on {PINNED}. Install vllm=={PINNED}, or "
        f"set {ANY_VERSION_ENV}=1 to try it (the agreement check still runs)")


def get(llm, name: str):
    """The vLLM internal called `name` in `PATHS`."""
    obj = llm
    for part in PATHS[name].split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise VLLMCompatError(
                f"vLLM {installed_version()}: `LLM.{PATHS[name]}` is gone (no `{part}`); "
                f"update turbo_rl/engine/vllm_compat.py PATHS[{name!r}]") from None
    return obj


def probe(llm, full_weights: bool) -> None:
    """Resolve every path and attribute the engine uses. `full_weights`: also the model."""
    objects = {"llm": llm, "llm_engine": llm.llm_engine, "scheduler": get(llm, "scheduler")}
    get(llm, "request_states")
    if full_weights:
        objects["model"] = get(llm, "model")
    for key, obj in objects.items():
        missing = [a for a in NEEDS[key] if not hasattr(obj, a)]
        if missing:
            raise VLLMCompatError(f"vLLM {installed_version()}: {key} has no {missing}; "
                                  "update turbo_rl/engine/vllm_compat.py")


def external_id(internal_id: str) -> str:
    """vLLM 0.35 internal ids are "`<external>`-<8 random chars>"."""
    return internal_id.rsplit("-", 1)[0]
