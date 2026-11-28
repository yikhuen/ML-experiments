# Fused Conv1D->SiLU->Selective SSM Scan->Gated RMSNorm on H100

## Reference semantics (bit-level details that matter for accuracy)

From `ref_impl.py`:
1. `u = silu(conv1d(pad(x), conv_weight.to(bf16), conv_bias.to(bf16), groups=D))` —
   conv weights are **rounded to bf16**, inputs are bf16, cudnn accumulates in fp32 and
   **rounds the result to bf16**, SiLU then also produces bf16. So `u` is a bf16 quantity.
2. `dt_f = softplus(dt.float())` (fp32), `A = -exp(A_log.float())` (fp32).
3. Scan in fp32: `h = h*exp(dt_f[:,t,:,None]*A) + (dt_f*u)[...,None]*B[:,t,None,:]`,
   `y[t] = sum_n h*C[t,n] + u*D_skip`.
4. `gated = y * silu(z.float())`, `out = gated * rsqrt(mean(gated^2) + 1e-6) * norm_weight`,
   cast to bf16.

We reproduce the two bf16 roundings of step 1 inside the kernel (free: 2 cvt ops) so the
only remaining deviation from the reference is `ex2.approx.f32` (~1 ulp) vs `expf`.

## Cost model (B=8, L=1024, D=512, N=16)

* State updates: `B*L*D*N = 67.1M` elements, each needing one `exp`.
  H100 MUFU throughput = 16/SM/clk * 132 SM * 1.755 GHz = 3.71e12/s  ->  **18.1 us floor**.
* HBM traffic: x, dt, z (8 MB each bf16) + B_in/C_in (0.5 MB) + intermediate gated
  (8 MB fp16) + output (8 MB) = ~41 MB -> ~14 us at 3 TB/s. Overlaps with the exp work.
* => a well-written single-pass implementation should land at ~20-30 us, i.e. ~3000x
  over the 80 ms reference python loop.

Consequence: any *two-pass* (chunked local scan + chunk-prefix fixup + re-scan) design
pays the 18 us exp bill twice, because the per-timestep cumulative decay cannot be
cached (it is `B*L*D*N` floats = 268 MB). So we use a **single sequential pass over L**,
parallelising only over `(batch, d_tile)`.

## Parallelism / layout

`grid = (B, D/BD)`. Each program owns `BD` channels of one batch row and walks the whole
sequence, keeping the SSM state `h` of shape `(BD, N)` live in registers.

`B * D/BD >= 132` (SM count) forces `BD <= 30`, so `BD = 16` (256 programs) or
`BD = 32` (128 programs). To avoid the instruction-efficiency problem of tiny
`(BD,)`-shaped Triton ops (16 lanes busy out of 128), the kernel processes `BT`
timesteps per iteration and resolves the intra-tile recurrence with
`tl.associative_scan` over a `(BT, BD, N)` block using the first-order linear
recurrence monoid `(a1,b1) o (a2,b2) = (a1*a2, b2 + a2*b1)`.
The scan's own prefix-product output `ca` is exactly the cumulative decay needed to
splice in the carry from the previous tile: `h[t] = h_local[t] + ca[t] * h_carry`.

The causal depthwise conv is fused in by loading a `(K, BT, BD)` halo tile of `x`
(indices `t - (K-1-k)`, masked below 0) and contracting over `K` -- no intermediate
tensor and no separate kernel.

The gated RMSNorm needs a reduction over the full `D`, which a `BD=16` program cannot
do, so it is a second kernel over the `(B*L, D)` rows of the `gated` intermediate.
`gated` is stored in **fp16** (not bf16): its dynamic range is tiny (|g| < ~10) while
bf16's 8-bit mantissa would inject ~0.4% relative error right before the tolerance
check. fp16 keeps that at ~0.05%.

## Numerics for out-of-range tiles

For `L % BT != 0` the tail tile masks loads to `other=0`. `b=0` for masked lanes
(B_in loads as 0) so `h_local` stays finite, and the corrupted carry is never used
because the loop exits. All stores are masked.
