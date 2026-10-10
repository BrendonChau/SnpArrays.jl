# `cuda_kernels.jl` on NVIDIA RTX PRO 6000 Blackwell Server Edition

## Environment

Reusing `/u/scratch/b/bhchau/tiled_work/lk.bed`.

| Fact | Value |
| --- | --- |
| GPU | `NVIDIA RTX PRO 6000 Blackwell Server Edition` |
| GPU memory | `94.972 GiB` |
| CUDA.jl | `6.4.2` |
| CUDA runtime | `13.4.0` |
| threads | `16` |
| Sys.CPU_NAME | `znver4` |
| VERSION | `1.12.7` |
| pkgdir | `/u/home/b/bhchau/projects/SnpArrays.jl/.claude/worktrees/tiled-prefetch` |
| m, n | `m = 8192, n = 49152` |

## Timings

Centered, scaled, mean-imputed. The last column is the relative difference from the `mul!` row of the same product.

| Type | Product | k | Variant | min ms | median ms | GFMA/s | rel. diff |
|---|---|---:|---|---:|---:|---:|---:|
| Float32 | A*x | 1 | mul! | 0.131 | 0.134 | 3083.29 | 0.0e+00 |
| Float32 | Aᵀ*y | 1 | mul! | 0.143 | 0.145 | 2809.94 | 0.0e+00 |
| Float32 | A*X | 8 | mul! (tiled) | 0.287 | 0.339 | 11227.22 | 0.0e+00 |
| Float32 | A*X | 8 | CuBLAS dense | 1.092 | 1.098 | 2950.79 | 6.7e-07 |
| Float32 | A*X | 8 | CuBLAS dense TF32 | 1.088 | 1.091 | 2959.90 | 3.0e-04 |
| Float32 | Aᵀ*X | 8 | mul! (tensor-core) | 0.448 | 0.502 | 7194.86 | 0.0e+00 |
| Float32 | Aᵀ*X | 8 | CuBLAS dense | 1.098 | 1.103 | 2934.11 | 2.8e-07 |
| Float32 | Aᵀ*X | 8 | CuBLAS dense TF32 | 1.110 | 1.115 | 2903.30 | 2.9e-04 |
| Float32 | A*X | 32 | mul! (tensor-core) | 0.569 | 0.777 | 22636.22 | 0.0e+00 |
| Float32 | A*X | 32 | tiled | 0.590 | 0.592 | 21848.89 | 6.5e-07 |
| Float32 | A*X | 32 | CuBLAS dense | 1.106 | 1.110 | 11654.55 | 1.1e-06 |
| Float32 | A*X | 32 | CuBLAS dense TF32 | 1.098 | 1.100 | 11732.32 | 3.1e-04 |
| Float32 | Aᵀ*X | 32 | mul! (tensor-core) | 0.526 | 0.766 | 24507.19 | 0.0e+00 |
| Float32 | Aᵀ*X | 32 | CuBLAS dense | 1.625 | 1.628 | 7929.52 | 4.7e-07 |
| Float32 | Aᵀ*X | 32 | CuBLAS dense TF32 | 1.123 | 1.126 | 11473.24 | 2.9e-04 |
| Float32 | A*X | 128 | mul! (tensor-core) | 1.516 | 1.744 | 33991.36 | 0.0e+00 |
| Float32 | A*X | 128 | tiled | 2.463 | 2.482 | 20923.57 | 1.2e-06 |
| Float32 | A*X | 128 | CuBLAS dense | 1.460 | 1.464 | 35304.97 | 1.0e-06 |
| Float32 | A*X | 128 | CuBLAS dense TF32 | 1.122 | 1.127 | 45941.38 | 3.0e-04 |
| Float32 | Aᵀ*X | 128 | mul! (tensor-core) | 1.391 | 1.396 | 37058.81 | 0.0e+00 |
| Float32 | Aᵀ*X | 128 | CuBLAS dense | 2.162 | 2.166 | 23836.92 | 9.6e-07 |
| Float32 | Aᵀ*X | 128 | CuBLAS dense TF32 | 1.124 | 1.129 | 45843.30 | 2.9e-04 |
| Float64 | A*x | 1 | mul! | 0.687 | 0.689 | 585.91 | 0.0e+00 |
| Float64 | Aᵀ*y | 1 | mul! | 0.582 | 0.629 | 691.60 | 0.0e+00 |
| Float64 | A*X | 8 | mul! (tiled) | 3.810 | 3.890 | 845.38 | 0.0e+00 |
| Float64 | A*X | 8 | CuBLAS dense | 3.848 | 3.853 | 837.14 | 1.2e-15 |
| Float64 | Aᵀ*X | 8 | mul! (tiled) | 4.138 | 4.142 | 778.39 | 0.0e+00 |
| Float64 | Aᵀ*X | 8 | CuBLAS dense | 19.208 | 19.218 | 167.70 | 2.2e-15 |
| Float64 | A*X | 32 | mul! (tiled) | 15.276 | 15.318 | 843.49 | 0.0e+00 |
| Float64 | A*X | 32 | CuBLAS dense | 15.202 | 15.209 | 847.60 | 1.4e-15 |
| Float64 | Aᵀ*X | 32 | mul! (tiled) | 16.263 | 16.277 | 792.26 | 0.0e+00 |
| Float64 | Aᵀ*X | 32 | CuBLAS dense | 20.593 | 24.692 | 625.70 | 3.1e-15 |
| Float64 | A*X | 128 | mul! (tiled) | 64.958 | 64.997 | 793.43 | 0.0e+00 |
| Float64 | A*X | 128 | CuBLAS dense | 73.910 | 73.940 | 697.33 | 5.5e-15 |
| Float64 | Aᵀ*X | 128 | mul! (tiled) | 64.989 | 65.005 | 793.05 | 0.0e+00 |
| Float64 | Aᵀ*X | 128 | CuBLAS dense | 82.384 | 82.392 | 625.61 | 2.9e-15 |

## Cross-package check

Float64, k = 8.

| Product | sum(abs2) |
| --- | ---: |
| `A*x` | 405890623.31679308 |
| `Aᵀ*y` | 402993804.33265293 |
| `A*X` | 3199276206.4847851 |
| `Aᵀ*X` | 3219362549.5903707 |

## Peak RSS

5524 MiB
