# Linear Algebra Benchmarks

These are recorded timings of [`SnpLinAlg`](snplinalg.md) products. `m` is the
number of samples, `n` the number of SNPs, and `k` the number of right-hand
sides. GFMA/s counts billions of genotypes times right-hand sides per second,
`m * n * k / time / 1e9`.

## A biobank-sized chromosome

Chromosome 21 of a synthetic cohort, `m = 1,008,000` and `n = 109,673`, with
`k = 128`, on an AMD EPYC 7542 (AVX2) with 32 threads. The genotypes take 28 GB
packed; as `Float32` numbers they would take 440 GB.

| Type | Product | Time | GFMA/s |
| --- | --- | ---: | ---: |
| `Float32` | `A * X` | 23.9 s | 592 |
| `Float32` | `transpose(A) * X` | 28.7 s | 493 |
| `Float64` | `A * X` | 62.0 s | 228 |
| `Float64` | `transpose(A) * X` | 56.2 s | 252 |

Source:
[`matmul_znver2_fork_t32_20261004-023735.md`](https://github.com/BrendonChau/SnpArrays.jl/blob/master/benchmark/results/matmul_znver2_fork_t32_20261004-023735.md),
October 2026. The register-tiled kernels, which run `transpose(A) * X` here,
have since become faster on AVX2; see [Later changes](@ref).

## Compared with SnpArrays v0.3.23

The registered version against this one, on an Intel Xeon 6736P (AVX-512) with
12 threads, `m = 7580` and `n = 54,051`. The results agree to `1e-14`.

| Type | Product | `k` | v0.3.23 | This version | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `Float32` | `A * X` | 1 | 30.8 ms | 12.1 ms | 2.55 |
| `Float32` | `A * X` | 8 | 45.6 ms | 45.4 ms | 1.01 |
| `Float32` | `A * X` | 32 | 82.3 ms | 54.4 ms | 1.51 |
| `Float32` | `A * X` | 128 | 261.6 ms | 205.3 ms | 1.27 |
| `Float32` | `transpose(A) * X` | 1 | 5.2 ms | 4.8 ms | 1.07 |
| `Float32` | `transpose(A) * X` | 8 | 26.8 ms | 17.0 ms | 1.58 |
| `Float32` | `transpose(A) * X` | 32 | 62.6 ms | 21.0 ms | 2.99 |
| `Float32` | `transpose(A) * X` | 128 | 228.0 ms | 88.2 ms | 2.58 |
| `Float64` | `A * X` | 1 | 55.3 ms | 20.0 ms | 2.77 |
| `Float64` | `A * X` | 8 | 59.3 ms | 47.3 ms | 1.26 |
| `Float64` | `A * X` | 32 | 139.0 ms | 99.2 ms | 1.40 |
| `Float64` | `A * X` | 128 | 499.6 ms | 377.0 ms | 1.33 |
| `Float64` | `transpose(A) * X` | 1 | 11.8 ms | 7.4 ms | 1.60 |
| `Float64` | `transpose(A) * X` | 8 | 43.0 ms | 17.4 ms | 2.47 |
| `Float64` | `transpose(A) * X` | 32 | 108.8 ms | 41.4 ms | 2.63 |
| `Float64` | `transpose(A) * X` | 128 | 395.5 ms | 177.9 ms | 2.22 |

Source:
[`x86_avx512_n1183.md`](https://github.com/BrendonChau/SnpArrays.jl/blob/master/benchmark/results/x86_avx512_n1183.md),
from before the lookup-table kernel for `A * X` and the changes below.

## Later changes

Three changes in December 2026 made the kernels faster without changing their
results. Each range covers `Float32` and `Float64` and several `k`, up to 32.

| Product | AVX-512 | AVX2 | Apple M1 |
| --- | ---: | ---: | ---: |
| `transpose(A) * X`, register tiles | unchanged | 1.3 to 2.0 times | 1.1 to 1.65 times |
| `A * X`, register tiles | 1.6 to 2.3 times | 1.3 to 1.6 times | unchanged |
| `A * X`, lookup tables | up to 1.06 times | up to 1.1 times | 1.15 times |

On the M1, `A * X` uses lookup tables only for `Float32` and `k >= 32`, so that
entry is for `k = 32`. The AVX2 kernels were timed on a processor with AVX-512, restricted to AVX2.
Source:
[`linalg_kernels_before_after_20261224.md`](https://github.com/BrendonChau/SnpArrays.jl/blob/master/benchmark/results/linalg_kernels_before_after_20261224.md).

## Other comparisons

- GENIE's mailman algorithm: [Comparison with GENIE's mailman products](@ref genie-comparison).
- On a GPU, `CuSnpArray` was last timed in 2021. On an Nvidia Titan V, its
  matrix-vector products were 30 to 50 times faster than OpenBLAS with 8
  threads on a dense matrix.

## Running the benchmarks

The scripts are in
[`benchmark/`](https://github.com/BrendonChau/SnpArrays.jl/tree/master/benchmark),
with instructions in its README. All recorded results are in
`benchmark/results/`.
