# Tuning evidence transcribed from source docstrings

The entries below are transcribed from docstrings in `src/linalg/tuning.jl`
at commit `17d9ce0`. No raw data, logs, scripts, or run dates accompany
them; each holds only what the docstring stated. Measurements from the same
docstrings that other files in this directory already record are not
repeated here.

## Environment

| Fact | Value |
| --- | --- |
| Host A | `znver4` cloud virtual machine, x86_64; reports AVX-512 F, VL, BW, DQ and CD; 8 threads |
| Host B | Haswell Xeon, AVX2 (16 `ymm` registers); 8 threads |
| Host C | Apple M1, 4 threads (environment in `linalg_kernels_apple-m1_fork_20261004-015303.md`) |
| Julia | not stated for hosts A and B |

## Findings

1. **AVX-512 detection, host A.** The CPU reports all five AVX-512
   features F, VL, BW, DQ and CD but fails Julia's `avx512` ISA tier, which
   also requires `pku`; a virtual machine can hide `pku`.
2. **`transpose(A)*X` tile columns, 64-byte vectors, host A**, m = 50000,
   n = 667095, k = 128: 4 and 6 columns were within 3% of each other, 1.7x
   faster than 8 columns and 2.0x faster than 2 columns.
3. **`transpose(A)*X` tile columns, 32-byte vectors, host B**, m = 50000,
   n = 660966, k = 128: 6 columns spilled 10 vectors per sample; 2 columns
   spilled none and were 1.33x faster than 6. The docstring attributed the
   spills to the 16 `ymm` registers of AVX2, which cannot hold the 6-column
   tile together with one live broadcast per column.
4. **Register budgets of `_register_tile_shape`**, as stated (counts, not
   compiler output, except where noted):
   - AVX2 `Float32`, `MR = 6`, `NR = 16`: 12 accumulators + 2 rhs + 1
     broadcast = 15 `ymm` registers.
   - AVX2 `Float64`, `MR = 6`, `NR = 8`: 15 `ymm` registers.
   - AVX-512, `MR = 8`: 19 `zmm` registers (compiler output agrees:
     `x86_avx512_n1183.md`, "Generated code").
   - NEON packs `W = 8` `Float32` lanes as two `q` registers and uses 30 of
     32 registers.
5. **Lookup-table `A*X` against the register-tiled kernel, host C**,
   m = 8192, n = 49152. Ratios are computed from the minimum times in
   `linalg_kernels_apple-m1_fork_20261004-015303.md` (`mul! (lookup)`
   against `tiled MR=6 (default)`):

   | T | k | lookup ms | register-tiled ms | lookup relative to tiled |
   | --- | --- | --- | --- | --- |
   | Float32 | 8 | 73.005 | 42.682 | 1.71x slower |
   | Float32 | 32 | 113.897 | 131.365 | 1.15x faster |
   | Float32 | 128 | 474.112 | 513.147 | 1.08x faster |
   | Float64 | 8 | 73.449 | 56.302 | 1.30x slower |
   | Float64 | 32 | 213.102 | 202.917 | 1.05x slower |
   | Float64 | 128 | 929.050 | 837.754 | 1.11x slower |

   These ratios set the aarch64 thresholds of `_detect_lookup_min_rhs`:
   32 rhs columns for `Float32`, and the lookup kernel off for `Float64`.
