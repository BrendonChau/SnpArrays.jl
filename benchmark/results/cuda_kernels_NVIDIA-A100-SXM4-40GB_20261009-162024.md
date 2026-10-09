# `cuda_kernels.jl` on NVIDIA A100-SXM4-40GB

## Environment

Reusing `/u/scratch/b/bhchau/.claude-tmp-code-julia-g15/claude-22840/lk.bed`.

| Fact | Value |
| --- | --- |
| GPU | `NVIDIA A100-SXM4-40GB` |
| GPU memory | `39.494 GiB` |
| CUDA.jl | `6.4.2` |
| CUDA runtime | `13.4.0` |
| threads | `16` |
| Sys.CPU_NAME | `znver2` |
| VERSION | `1.12.7` |
| pkgdir | `/u/home/b/bhchau/projects/SnpArrays.jl/.claude/worktrees/dmma-float64` |
| m, n | `m = 8192, n = 49152` |

## Timings

Centered, scaled, mean-imputed. The last column is the relative difference from the `mul!` row of the same product.

| Type | Product | k | Variant | min ms | median ms | GFMA/s | rel. diff |
|---|---|---:|---|---:|---:|---:|---:|
| Float32 | A*x | 1 | mul! | 0.451 | 0.456 | 893.67 | 0.0e+00 |
| Float32 | Aᵀ*y | 1 | mul! | 0.523 | 0.525 | 769.50 | 0.0e+00 |
| Float32 | A*X | 8 | mul! (tiled) | 1.031 | 1.036 | 3123.86 | 0.0e+00 |
| Float32 | A*X | 8 | CuBLAS dense | 1.292 | 1.302 | 2492.65 | 1.4e-06 |
| Float32 | A*X | 8 | CuBLAS dense TF32 | 1.167 | 1.174 | 2759.41 | 3.1e-04 |
| Float32 | Aᵀ*X | 8 | mul! (tensor-core) | 0.885 | 0.972 | 3640.89 | 0.0e+00 |
| Float32 | Aᵀ*X | 8 | tiled | 1.323 | 1.324 | 2434.77 | 1.2e-06 |
| Float32 | Aᵀ*X | 8 | CuBLAS dense | 2.282 | 2.362 | 1411.27 | 1.2e-06 |
| Float32 | Aᵀ*X | 8 | CuBLAS dense TF32 | 1.223 | 1.230 | 2634.61 | 2.9e-04 |
| Float32 | A*X | 32 | mul! (tensor-core) | 0.993 | 1.062 | 12972.07 | 0.0e+00 |
| Float32 | A*X | 32 | tiled | 2.536 | 2.537 | 5079.90 | 8.4e-07 |
| Float32 | A*X | 32 | CuBLAS dense | 2.008 | 2.015 | 6416.58 | 1.2e-06 |
| Float32 | A*X | 32 | CuBLAS dense TF32 | 1.180 | 1.186 | 10922.67 | 3.1e-04 |
| Float32 | Aᵀ*X | 32 | mul! (tensor-core) | 0.933 | 1.029 | 13812.20 | 0.0e+00 |
| Float32 | Aᵀ*X | 32 | tiled | 2.570 | 2.574 | 5013.11 | 9.9e-07 |
| Float32 | Aᵀ*X | 32 | CuBLAS dense | 2.322 | 2.331 | 5548.02 | 1.6e-06 |
| Float32 | Aᵀ*X | 32 | CuBLAS dense TF32 | 1.194 | 1.200 | 10791.52 | 2.9e-04 |
| Float32 | A*X | 128 | mul! (tensor-core) | 3.145 | 3.255 | 16389.33 | 0.0e+00 |
| Float32 | A*X | 128 | tiled | 11.177 | 11.203 | 4611.24 | 1.5e-06 |
| Float32 | A*X | 128 | CuBLAS dense | 7.863 | 7.891 | 6554.45 | 2.0e-06 |
| Float32 | A*X | 128 | CuBLAS dense TF32 | 1.335 | 1.338 | 38597.89 | 3.0e-04 |
| Float32 | Aᵀ*X | 128 | mul! (tensor-core) | 2.924 | 2.925 | 17629.30 | 0.0e+00 |
| Float32 | Aᵀ*X | 128 | tiled | 10.080 | 10.094 | 5112.93 | 1.2e-06 |
| Float32 | Aᵀ*X | 128 | CuBLAS dense | 7.976 | 7.990 | 6461.89 | 1.6e-06 |
| Float32 | Aᵀ*X | 128 | CuBLAS dense TF32 | 1.298 | 1.305 | 39693.73 | 2.9e-04 |
| Float64 | A*x | 1 | mul! | 0.549 | 0.550 | 733.61 | 0.0e+00 |
| Float64 | Aᵀ*y | 1 | mul! | 0.746 | 0.748 | 539.39 | 0.0e+00 |
| Float64 | A*X | 8 | mul! (tensor-core) | 1.142 | 1.148 | 2821.28 | 0.0e+00 |
| Float64 | A*X | 8 | tiled | 1.531 | 1.539 | 2104.17 | 0.0e+00 |
| Float64 | A*X | 8 | CuBLAS dense | 2.311 | 2.318 | 1393.77 | 3.5e-15 |
| Float64 | Aᵀ*X | 8 | mul! (tensor-core) | 1.531 | 1.534 | 2104.17 | 0.0e+00 |
| Float64 | Aᵀ*X | 8 | tiled | 2.291 | 2.295 | 1406.23 | 2.2e-15 |
| Float64 | Aᵀ*X | 8 | CuBLAS dense | 2.444 | 2.445 | 1317.86 | 3.1e-15 |
| Float64 | A*X | 32 | mul! (tensor-core) | 4.222 | 4.364 | 3051.88 | 0.0e+00 |
| Float64 | A*X | 32 | tiled | 4.960 | 4.963 | 2597.63 | 0.0e+00 |
| Float64 | A*X | 32 | CuBLAS dense | 2.386 | 2.396 | 5400.39 | 3.5e-15 |
| Float64 | Aᵀ*X | 32 | mul! (tensor-core) | 3.978 | 4.045 | 3238.84 | 0.0e+00 |
| Float64 | Aᵀ*X | 32 | tiled | 4.688 | 4.696 | 2748.56 | 1.9e-15 |
| Float64 | Aᵀ*X | 32 | CuBLAS dense | 2.904 | 2.909 | 4436.85 | 9.1e-16 |
| Float64 | A*X | 128 | mul! (tensor-core) | 11.913 | 11.952 | 4326.25 | 0.0e+00 |
| Float64 | A*X | 128 | tiled | 22.334 | 22.350 | 2307.63 | 1.5e-15 |
| Float64 | A*X | 128 | CuBLAS dense | 7.065 | 7.066 | 7295.50 | 1.5e-15 |
| Float64 | Aᵀ*X | 128 | mul! (tensor-core) | 8.992 | 9.013 | 5731.88 | 0.0e+00 |
| Float64 | Aᵀ*X | 128 | tiled | 16.568 | 16.627 | 3110.73 | 0.0e+00 |
| Float64 | Aᵀ*X | 128 | CuBLAS dense | 5.672 | 5.678 | 9086.78 | 2.9e-15 |

## Cross-package check

Float64, k = 8.

| Product | sum(abs2) |
| --- | ---: |
| `A*x` | 405890623.31679308 |
| `Aᵀ*y` | 402993804.33265293 |
| `A*X` | 3199276206.4847851 |
| `Aᵀ*X` | 3219362549.5903711 |

## Peak RSS

5353 MiB
