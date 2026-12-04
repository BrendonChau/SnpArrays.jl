# SnpLinAlg: matrix-free genotype products

`SnpLinAlg{T}` wraps a `SnpArray` as an `AbstractMatrix{T}` and multiplies it
by vectors and matrices without decoding the genotypes to floating point.
This page describes the public interface, the numerical conventions, and the
kernels behind `mul!`. Let ``A \in \mathbb{R}^{m \times n}`` denote the
transformed genotype matrix, with ``m`` samples (rows) and ``n`` SNPs
(columns), and let ``k`` denote the number of right-hand-side (rhs) columns.

## Construction

```julia
using SnpArrays, LinearAlgebra
s = SnpArray(SnpArrays.datadir("EUR_subset.bed"))
A = SnpLinAlg{Float64}(s; model = ADDITIVE_MODEL, center = true,
                       scale = true, impute = true)
```

| Keyword | Default | Effect |
| --- | --- | --- |
| `model` | `ADDITIVE_MODEL` | genotype coding: additive, dominant, or recessive |
| `center` | `false` | subtract the column mean ``\mu_j`` |
| `scale` | `false` | divide by the column standard deviation ``\sigma_j`` |
| `impute` | `true` | missing genotypes take ``\mu_j``; with `false` they are `NaN` |

`T` is `Float32` or `Float64`. A view `view(s, :, j1:j2)` of a `SnpArray` is
also accepted; its columns are copied.

Under the additive model ``\sigma_j^2 = \mu_j (1 - \mu_j / 2)``, and under the
dominant and recessive models ``\sigma_j^2 = \mu_j (1 - \mu_j)``. A
monomorphic column has ``\sigma_j = 0`` and is left unscaled.

## Products

| Call | Computes |
| --- | --- |
| `mul!(y, A, x)` | ``y = A x`` |
| `mul!(Y, A, X)` | ``Y = A X`` |
| `mul!(y, transpose(A), x)` | ``y = A^\top x`` |
| `mul!(Y, transpose(A), X)` | ``Y = A^\top X`` |
| `mul!(Y, transpose(A), X, cols)` | ``Y = A_{:,\mathrm{cols}}^\top X`` for `cols::UnitRange{Int}` |
| `mul!(Y, A, X, α, β)` | ``Y = \alpha A X + \beta Y``, and likewise for the transpose |
| `sum(abs2, A; dims = 1)` | column sums of squares, from genotype counts |

`adjoint(A)` behaves as `transpose(A)`. Products are multithreaded through
`Threads.@spawn`; start Julia with `-t N` to use ``N`` threads.

### Element types

All of `out`, `A`, and `rhs` may share one element type. A `SnpLinAlg{Float32}`
also accepts `Float64` `out` and `rhs`: the rhs is rounded to `Float32`, the
arithmetic runs in `Float32`, and partial sums over runs of SNPs are added to a
`Float64` output, which bounds the length of any single-precision sum. Other
combinations throw an `ArgumentError`.

### Missing values

With `impute = false`, missing genotypes are `NaN` and propagate through every
product, including when the matching rhs entry is zero.

### Thread safety

Each `SnpLinAlg` owns a packing workspace that matrix products reuse, so a
repeated product of the same shape allocates nothing after the first.
Concurrent matrix products on one `SnpLinAlg` are serialized by a lock.

## Streaming from disk

`SnpLinAlgStream{T}` iterates one or more `.bed` files as consecutive column
chunks, each a `SnpLinAlg{T}`, without holding ``A`` in memory. A background
task reads the next chunk while the current one is in use.

```julia
stream = SnpLinAlgStream{Float32}("genotypes.bed"; width = 4096)
streamed_mul!(Y, stream, X)                      # Y = A X
streamed_mul!(Z, stream, W; transpose = true)    # Z = Aᵀ W
streamed_grm_mul!(V, stream, Q)                  # V = A diag(s) Aᵀ Q
```

`streamed_grm_mul!` forms the genetic relationship matrix product
``V = A \operatorname{diag}(s) A^\top Q`` in one pass, where ``s`` is a scalar
or per-SNP weight (default ``1/n``). Centering and scaling are computed per
chunk, so each chunk carries the statistics of its own SNPs, which match the
whole-matrix statistics because they are per column.

## Implementation

### Genotype values

PLINK stores each genotype as a 2-bit code, four samples per byte, column
major. At construction `SnpLinAlg` tabulates the four values each code takes
in column ``j`` after the chosen model, imputation, centering, and scaling, in
a ``4 \times n`` matrix `values`. Every kernel decodes a code ``c`` at
``(i, j)`` to `values[c + 1, j]`. Centering, scaling, and imputation therefore
cost nothing per entry, and the kernels contain no branches on the model.

### Kernels

All SIMD kernels are written with [SIMD.jl](https://github.com/eschnett/SIMD.jl)
on explicit `Vec{W, T}` registers. A generic scalar fallback in
`src/linalg/scalar.jl` handles other array types.

- **Vector products** (`A*x`, `Aᵀ*x`). Sixteen samples are decoded at a time
  by a byte shuffle and per-lane shifts, then the four column values are
  selected per lane. `A*x` partitions samples across tasks with the output
  block held in L1; `Aᵀ*x` partitions SNPs and reduces each column with a SIMD
  tree sum.
- **Register-tiled matrix products** (`A*X`, `Aᵀ*X`). Rhs columns are packed
  into a contiguous panel, and an ``M_R \times 2W`` block of the output stays
  in registers while one dimension is swept, as in a BLAS micro-kernel. Here
  ``W`` is the number of `T` lanes per register and ``M_R`` the number of
  accumulator rows, chosen per host so the tile fits the register file
  without spills.
- **Lookup-table `A*X`**. For each block of four SNPs, every one of the
  ``4^4 = 256`` code combinations is paired with a precomputed row
  ``\sum_{l=1}^4 \mathrm{values}[c_l + 1, j_l] \, X_{j_l, :}``. A sample's
  contribution from the block is then one table row, selected by the byte of
  its four codes, which replaces four multiply-adds per rhs column with one
  add. Tables are built per chunk of 1024 SNPs and shared by all tasks. This
  path is used when ``m \ge 2048`` and ``k`` reaches a host threshold
  (``k \ge 4`` on x86_64; ``k \ge 32`` for `Float32` and never for `Float64`
  on aarch64).

### Host tuning

At load time the package detects the register width (64 bytes when the CPU
reports AVX-512 F, VL, BW, DQ and CD, otherwise 32) and sets the tile shape and
lookup thresholds from it. Block sizes come from byte budgets sized for a
32 to 48 KB L1 data cache and a 256 KB L2 slice. The constants and the
measurements behind each are documented in `src/linalg/tuning.jl`.

### Differences from upstream

Relative to OpenMendel/SnpArrays.jl, which implemented these products in
`src/linalg_direct.jl` with LoopVectorization.jl:

- LoopVectorization and VectorizationBase are removed; kernels use SIMD.jl.
- Decoding goes through the precomputed `values` table rather than branching
  on the model and the mean per entry.
- Matrix products use register tiling with packed panels, and `A*X` gains the
  lookup-table kernel.
- `Float32` operators accept `Float64` inputs and outputs.
- `sum(abs2, A; dims = 1)`, `SnpLinAlg` from a column view, the `cols` form of
  the transposed product, and the streaming types are new.
- The GPU path (`CuSnpArray`) is unchanged.

## Benchmarks

Scripts are in `benchmark/` and recorded results in `benchmark/results/`.
Two reference points from those files:

- On a Xeon 6736P (AVX-512, 12 threads, ``m = 7580``, ``n = 54051``), this
  implementation was faster than registered SnpArrays v0.3.23 in all 16
  operation, type, and ``k`` cells after tuning, with results matching to
  ``10^{-14}`` (`x86_avx512_n1183.md`).
- On an EPYC 7542 (AVX2, 32 threads) for chromosome 21 of a synthetic cohort
  (``m = 1{,}008{,}000``, ``n = 109{,}673``, ``k = 128``), `Float32` `A*X` ran
  at 592 GFMA/s and `Aᵀ*X` at 493 GFMA/s; `Float64` ran at 228 and 252 GFMA/s
  (`matmul_znver2_fork_t32_20261004-023735.md`).
