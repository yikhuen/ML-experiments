"""Entry point for verl's PPO/GRPO trainer with the MiMo GAR estimator registered.

verl 0.9.1 resolves an unknown ``algorithm.adv_estimator`` through
``core_algos.get_adv_estimator_fn(name)``, which only looks in
``ADV_ESTIMATOR_REGISTRY``. That registry is populated by import side effect, so
``mimo_gar`` must be imported *in the driver process* (the process that runs
``RayPPOTrainer.fit`` and therefore calls ``compute_advantage``) before the first
training step. ``verl.trainer.main_ppo`` has no "import this module first" hook,
so we wrap it: import the estimator, then hand over to verl's hydra main
untouched.

Used identically to ``python -m verl.trainer.main_ppo``::

    python main_mimo_ppo.py algorithm.adv_estimator=mimo_gar ...
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import mimo_gar  # noqa: F401,E402  -- registers "mimo_gar" in verl's registry

from verl.trainer.main_ppo import main  # noqa: E402

if __name__ == "__main__":
    # Fail loudly here rather than 10 minutes into a run if registration broke.
    from verl.trainer.ppo import core_algos

    assert core_algos.get_adv_estimator_fn("mimo_gar") is mimo_gar.compute_mimo_gar_advantage
    print("[main_mimo_ppo] GAR estimator registered as 'mimo_gar'", flush=True)
    main()
