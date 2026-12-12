# SnpLinAlg against the GENIE mailman products

Harness and scripts: `benchmark/genie_mailman/`. The harness links GENIE's `MatMult` class and `mailman.h`, unmodified, from <https://github.com/sriramlab/GENIE> at commit `19a97d4` (2026-09-17). It fills GENIE's `genotype` object from a `.bed` file the way GENIE's own reader does. Then it times `multiply_y_pre` ($\mathbf{Z}^\top\mathbf{U}$) and `multiply_y_post` ($\mathbf{Z}\mathbf{W}$, returned transposed) with `subtract_means = true` and `var_normalize = true`. `snp.jl` times `mul!` on `SnpLinAlg{Float32}(s; center = true, scale = true)` for the same file and the same $\mathbf{U}$, $\mathbf{W}$. It also compares both outputs with `SnpLinAlg{Float64}`.

## Environment

| Fact | Value |
| --- | --- |
| CPU | Intel Xeon (`Sys.CPU_NAME = sapphirerapids`), cloud VM, 4 vCPUs, 15 GB |
| Cache | L1d 48 KiB, L2 2 MiB per vCPU; L3 260 MiB shared |
| SnpArrays | fork, `VECTOR_BYTES[] = 64`, `LOOKUP_MIN_RHS[] = (4, 4)` |
| Julia | 1.12.7 |
| GENIE build | g++ 13.3, `-O3 -DNDEBUG -std=c++14`, `SSE_SUPPORT` off (GENIE's CMake default), single precision `MatrixXdr` (default), double-precision mailman workspaces |
| Data | simulated, Hardy–Weinberg genotypes, MAF uniform on (0.05, 0.5), no missing values, seed 20261204 |
| Timing | minimum of 3 runs after one warm-up run |

## Timings (seconds) and mailman / SnpLinAlg ratios

| $n$ | $m$ | $b$ | threads | mailman $\mathbf{Z}^\top\mathbf{U}$ | SnpLinAlg $\mathbf{Z}^\top\mathbf{U}$ | ratio | mailman $\mathbf{Z}\mathbf{W}$ | SnpLinAlg $\mathbf{Z}\mathbf{W}$ | ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 100,000 | 10 | 1 | 2.25 | 0.55 | 4.1 | 1.60 | 0.52 | 3.1 |
| 10,000 | 100,000 | 10 | 4 | 1.21 | 0.16 | 7.6 | 0.52 | 0.36 | 1.5 |
| 10,000 | 100,000 | 50 | 1 | 11.56 | 1.24 | 9.3 | 9.01 | 1.28 | 7.0 |
| 10,000 | 100,000 | 50 | 4 | 3.62 | 0.34 | 10.6 | 2.42 | 0.60 | 4.0 |
| 10,000 | 100,000 | 100 | 1 | 23.37 | 2.44 | 9.6 | 19.76 | 2.67 | 7.4 |
| 10,000 | 100,000 | 100 | 4 | 6.58 | 0.68 | 9.6 | 5.01 | 0.98 | 5.1 |
| 50,000 | 50,000 | 10 | 1 | 3.95 | 1.38 | 2.9 | 3.13 | 1.23 | 2.5 |
| 50,000 | 50,000 | 10 | 4 | 1.66 | 0.40 | 4.2 | 0.95 | 0.42 | 2.2 |
| 50,000 | 50,000 | 50 | 1 | 19.59 | 3.12 | 6.3 | 16.06 | 2.86 | 5.6 |
| 50,000 | 50,000 | 50 | 4 | 5.54 | 0.83 | 6.7 | 4.63 | 0.91 | 5.1 |
| 50,000 | 50,000 | 100 | 1 | 43.11 | 6.48 | 6.7 | 45.15 | 6.89 | 6.6 |
| 50,000 | 50,000 | 100 | 4 | 13.14 | 1.71 | 7.7 | 14.23 | 1.71 | 8.3 |
| 200,000 | 10,000 | 10 | 1 | 5.67 | 1.13 | 5.0 | 4.04 | 0.90 | 4.5 |
| 200,000 | 10,000 | 10 | 4 | 3.23 | 0.31 | 10.6 | 1.69 | 0.27 | 6.1 |
| 200,000 | 10,000 | 50 | 1 | 47.99 | 2.73 | 17.6 | 33.77 | 2.14 | 15.8 |
| 200,000 | 10,000 | 50 | 4 | 16.74 | 0.71 | 23.6 | 10.24 | 0.68 | 15.0 |
| 200,000 | 10,000 | 100 | 1 | 107.71 | 4.77 | 22.6 | 74.00 | 5.11 | 14.5 |
| 200,000 | 10,000 | 100 | 4 | 30.95 | 1.33 | 23.2 | 19.98 | 1.05 | 19.0 |

## Speedup from 1 to 4 threads

| $n$ | $m$ | $b$ | mailman $\mathbf{Z}^\top\mathbf{U}$ | SnpLinAlg $\mathbf{Z}^\top\mathbf{U}$ | mailman $\mathbf{Z}\mathbf{W}$ | SnpLinAlg $\mathbf{Z}\mathbf{W}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 100,000 | 10 | 1.87 | 3.43 | 3.07 | 1.44 |
| 10,000 | 100,000 | 50 | 3.19 | 3.63 | 3.72 | 2.13 |
| 10,000 | 100,000 | 100 | 3.55 | 3.58 | 3.94 | 2.73 |
| 50,000 | 50,000 | 10 | 2.38 | 3.50 | 3.31 | 2.89 |
| 50,000 | 50,000 | 50 | 3.53 | 3.76 | 3.47 | 3.15 |
| 50,000 | 50,000 | 100 | 3.28 | 3.79 | 3.17 | 4.03 |
| 200,000 | 10,000 | 10 | 1.76 | 3.69 | 2.40 | 3.27 |
| 200,000 | 10,000 | 50 | 2.87 | 3.86 | 3.30 | 3.14 |
| 200,000 | 10,000 | 100 | 3.48 | 3.58 | 3.70 | 4.86 |

A speedup above 4 (the last row) shows the noise level of a shared VM.

## Accuracy against `SnpLinAlg{Float64}` (relative Frobenius error, 1 thread)

| $n$ | $m$ | $b$ | SnpLinAlg $\mathbf{Z}^\top\mathbf{U}$ | SnpLinAlg $\mathbf{Z}\mathbf{W}$ | mailman $\mathbf{Z}^\top\mathbf{U}$ | mailman $\mathbf{Z}\mathbf{W}$ |
|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | 100,000 | 10 | 8.1e-07 | 3.5e-07 | 1.8e-06 | 5.4e-08 |
| 10,000 | 100,000 | 50 | 5.7e-07 | 3.5e-07 | 1.4e-06 | 4.9e-08 |
| 10,000 | 100,000 | 100 | 4.2e-07 | 3.5e-07 | 1.5e-06 | 4.9e-08 |
| 50,000 | 50,000 | 10 | 8.1e-07 | 3.3e-07 | 2.3e-06 | 5.1e-08 |
| 50,000 | 50,000 | 50 | 5.9e-07 | 3.2e-07 | 3.5e-06 | 4.9e-08 |
| 50,000 | 50,000 | 100 | 4.5e-07 | 3.2e-07 | 2.9e-06 | 4.9e-08 |
| 200,000 | 10,000 | 10 | 8.3e-07 | 3.0e-07 | 8.8e-06 | 5.3e-08 |
| 200,000 | 10,000 | 50 | 6.3e-07 | 3.0e-07 | 7.6e-06 | 5.1e-08 |
| 200,000 | 10,000 | 100 | 5.4e-07 | 3.0e-07 | 7.0e-06 | 4.9e-08 |

## Compiler flags

The cell $n = m = 50{,}000$, $b = 50$ was rerun with GENIE built with `-O3 -march=native` (2 timed runs). It took 16.2 s and 16.4 s at 1 thread and 4.8 s and 5.1 s at 4 threads, against 19.6 s and 16.1 s, and 5.5 s and 4.6 s, with the default build. The change is under 20% in either direction and leaves every ratio above 3.
