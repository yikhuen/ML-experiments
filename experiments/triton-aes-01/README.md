# Local Bug-Fix Workspace (`JonathanSalwan/Triton`)

- `triton_src/` contains a local snapshot of `JonathanSalwan/Triton` (no upstream remote — keep all changes strictly local!).
- **DO NOT MODIFY** `eval_triton.py`.
- Run incremental C++ Ninja builds + verifier tests remotely via:
  ```bash
  python scripts/run_gpu.py --gpu cpp-build --cmd "python experiments/triton-aes-01/eval_triton.py"
  ```
- The remote builder pre-compiles `JonathanSalwan/Triton` at `/opt/triton` and incrementally overlays only your modified files in `triton_src/`, so rebuilds typically take 5–20 seconds.

## Verification scripts (local additions for issue #1503)

- `eval_triton.py` (read-only): official verifier, writes `metrics.json`.
- `test_aes_extra.py`: end-to-end FIPS-197 C.1 AES-128 encrypt/decrypt (AESKEYGENASSIST key schedule,
  AESENC/AESENCLAST/AESIMC/AESDEC/AESDECLAST), VEX upper-lane zeroing, Z3 inversions, taint.
- `probe_edges.py`: edge cases: all Triton modes, exhaustive S-box/lane coverage, aliasing, REX/VEX high
  registers, SIB/RIP-relative/unaligned memory, lazy-memory and register callbacks, flags and
  read/written-register bookkeeping, 32-bit x86, VAES 256/512-bit lane forms, symbolic-path cross-checks.

```bash
python scripts/run_gpu.py --gpu cpp-build --cmd "python experiments/triton-aes-01/eval_triton.py && python experiments/triton-aes-01/test_aes_extra.py && python experiments/triton-aes-01/probe_edges.py"
```

Caveats:
- `eval_triton.py`'s ctest filter (`-R test_x86|test_semantics|test_ast`) matches no registered test, so
  `ctest_ok` is vacuous; run `ctest --test-dir /opt/triton/build -E test-python` and the Python unittests
  under `/opt/triton/src/testers/unittests` for real regression coverage.
- The overlay preserves source mtimes (`copy2`). If the worker's prebuilt tree is reset, ninja can consider
  stale objects up to date (`build_s` < 1s with no AES semantics). `touch` the modified sources and check
  that `x86Semantics.cpp.o` is newer than `/opt/triton/src/libtriton/arch/x86/x86Semantics.cpp`.
