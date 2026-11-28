# Local Bug-Fix Workspace (`JonathanSalwan/Triton`)

- `triton_src/` contains a local snapshot of `JonathanSalwan/Triton` (no upstream remote — keep all changes strictly local!).
- **DO NOT MODIFY** `eval_triton.py`.
- Run incremental C++ Ninja builds + verifier tests remotely via:
  ```bash
  python scripts/run_gpu.py --gpu cpp-build --cmd "python experiments/triton-aes-03/eval_triton.py"
  ```
- The remote builder pre-compiles `JonathanSalwan/Triton` at `/opt/triton` and incrementally overlays only your modified files in `triton_src/`, so rebuilds typically take 5–20 seconds.
