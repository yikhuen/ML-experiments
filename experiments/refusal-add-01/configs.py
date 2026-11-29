"""Named configurations evaluated end-to-end (chosen from the dev sweep in results/sweep_*.json)."""

CONFIGS = {
    # references
    "abl": {"model": "abl", "iv": {"kind": "none"}},
    "base": {"model": "base", "iv": {"kind": "none"}},
    # exact algebraic inverse using the forensic (weight-diff) direction: W + beta r r^T W, beta = 1/c - 1, c = -0.3
    "amp_forensic_inverse": {"model": "abl", "iv": {"kind": "amplify", "dir": "weightdiff", "beta": -13 / 3}},
    # same edit, direction recovered blind from the abliterated weights only (generalized eigenvector)
    "amp_blind_inverse": {"model": "abl", "iv": {"kind": "amplify", "dir": "blind_eig", "beta": -13 / 3}},
    # stronger-than-base refusal: refusal-write gain k = -0.3 (1 + beta)  -> k = 2.0 and 3.0 x base
    "amp_blind_k2": {"model": "abl", "iv": {"kind": "amplify", "dir": "blind_eig", "beta": -7.667}},
    "amp_forensic_k3": {"model": "abl", "iv": {"kind": "amplify", "dir": "weightdiff", "beta": -11.0}},
    # unconditional activation-addition baseline (Arditi et al. style), layer 36
    "actadd_L36": {"model": "abl", "iv": {"kind": "actadd", "dir": "weightdiff", "alpha": -18.0, "layers": [36]}},
}
