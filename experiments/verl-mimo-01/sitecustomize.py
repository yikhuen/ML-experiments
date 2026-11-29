"""Process-wide compatibility shims for the verl 0.9.1 + vLLM 0.34.0 worker image.

Python imports ``sitecustomize`` automatically at interpreter startup for every process whose
``sys.path`` contains it, so putting this module on ``PYTHONPATH`` is the one delivery mechanism
that reaches **all** of the processes this job spawns: the launcher, the Ray driver, the Ray
actors (``TaskRunner``, rollout/actor workers), the reward-loop workers, *and* the vLLM engine
workers that vLLM's ``MultiprocExecutor`` spawns. That last group is the reason this file
exists -- they are plain ``multiprocessing`` spawn children, not Ray workers, so Ray's
``runtime_env.worker_process_setup_hook`` never runs in them.

Shim 1: ``WeightsMapper.get_unstacked_mapper``
----------------------------------------------
verl 0.9.1's vLLM LoRA loader does::

    if is_version_ge(minver="0.25.0"):
        hf_to_vllm_mapper = hf_to_vllm_mapper.get_unstacked_mapper()

(``verl/utils/vllm/utils.py``). vLLM 0.34.0 satisfies that version gate but renamed the method
to ``get_rename_mapper``, so every vLLM worker died with::

    AttributeError: 'WeightsMapper' object has no attribute 'get_unstacked_mapper'

``get_rename_mapper`` is the semantic match, not merely a same-shaped method: it returns
``replace(self, orig_to_new_stacked={}, weights_transforms=[], ...)`` -- i.e. the rename-only
("unstacked") mapper, which its own docstring says is required or LoRA name parsing fails. So
the shim aliases the old name onto it rather than reimplementing anything.

Shim 2: GAR advantage estimator registration (fallback)
------------------------------------------------------
``mimo_gar_hook.setup()`` is normally installed via Ray's ``worker_process_setup_hook``. This
is a zero-cost safety net: it fires only once ``verl.trainer.ppo.ray_trainer`` is *already* in
``sys.modules``, so it imports nothing new and does nothing in processes that never load verl.

Both shims are idempotent, fail soft (a broken shim must not take down training), and are
skipped entirely when ``MIMO_NO_SITECUSTOMIZE=1``.

Note the hook deliberately inspects ``sys.modules`` instead of importing anything eagerly:
importing vLLM or verl at interpreter startup in every process would cost minutes across the
job and could perturb CUDA initialization order in the engine workers.
"""

from __future__ import annotations

import builtins
import os
import sys

_VLLM_UTILS = "vllm.model_executor.models.utils"
_VERL_TRAINER = "verl.trainer.ppo.ray_trainer"

_done: dict[str, bool] = {}


def _log(msg: str) -> None:
    print(f"[sitecustomize] {msg}", flush=True)


def _shim_weights_mapper(mod) -> bool:
    """Returns True when the shim is settled; False to retry on a later import.

    Retrying matters: Python inserts a module into ``sys.modules`` *before* executing its body,
    so the first time this fires -- from a nested import inside vLLM's own import graph --
    ``WeightsMapper`` may not be defined yet. Treating that as "done" would silently leave the
    patch unapplied, which is exactly what happened before this returned a status.
    """
    wm = getattr(mod, "WeightsMapper", None)
    if wm is None:
        return False  # module still initializing
    if hasattr(wm, "get_unstacked_mapper"):
        return True  # new enough vLLM, or already shimmed
    rename = getattr(wm, "get_rename_mapper", None)
    if rename is None:
        _log(
            "WARNING: WeightsMapper has neither get_unstacked_mapper nor get_rename_mapper; "
            "verl's LoRA loader will fail"
        )
        return True
    wm.get_unstacked_mapper = rename
    _log(f"WeightsMapper.get_unstacked_mapper -> get_rename_mapper (pid {os.getpid()})")
    return True


def _shim_gar(_mod) -> bool:
    try:
        import mimo_gar_hook
    except Exception as exc:
        _log(f"GAR fallback unavailable: {type(exc).__name__}: {exc}")
        return True
    return bool(mimo_gar_hook.setup())


_SHIMS = (
    (_VLLM_UTILS, _shim_weights_mapper),
    (_VERL_TRAINER, _shim_gar),
)


_busy = False


def _run_ready_shims() -> None:
    global _busy
    if _busy:
        # A shim's own imports re-enter the wrapper; don't recurse into ourselves.
        return
    _busy = True
    try:
        for name, fn in _SHIMS:
            if _done.get(name):
                continue
            mod = sys.modules.get(name)
            if mod is None:
                continue
            try:
                if fn(mod):
                    _done[name] = True
            except Exception as exc:  # never break the host process over a shim
                _done[name] = True  # a raising shim must not retry on every import
                _log(f"shim for {name} failed: {type(exc).__name__}: {exc}")
    finally:
        _busy = False


def _install() -> None:
    real_import = builtins.__import__

    def _import(name, *args, **kwargs):
        mod = real_import(name, *args, **kwargs)
        if len(_done) < len(_SHIMS):
            _run_ready_shims()
        return mod

    builtins.__import__ = _import
    _run_ready_shims()  # in case a target is somehow already imported


if os.environ.get("MIMO_NO_SITECUSTOMIZE") != "1":
    _install()
