"""SNP columns per shared-memory stage of the Float64 tensor-core `A*X`."""
const DMMA_BN = 32

"""
Samples per shared-memory stage of the Float64 tensor-core
`transpose(A)*X`.
"""
const DMMA_T_BS = 32

"""Fewest rhs columns for which Float64 products use the tensor cores."""
const DMMA_MIN_RHS = 2

"""
LLVM body issuing the FP64 `m8n8k4` `mma.sync` as inline PTX; the NVVM
intrinsic `llvm.nvvm.mma.m8n8k4.row.col.f64` called through `llvmcall`
compiles to a kernel exception with this toolchain.
"""
const DMMA_BODY = """
    %r = call { double, double } asm "mma.sync.aligned.m8n8k4.row.col.\
    f64.f64.f64.f64 {\$0,\$1}, {\$2}, {\$3}, {\$4,\$5};", \
    "=d,=d,d,d,d,d"(double %0, double %1, double %2, double %3)
    %d0 = extractvalue { double, double } %r, 0
    %d1 = extractvalue { double, double } %r, 1
    %t0 = insertvalue [2 x double] undef, double %d0, 0
    %t1 = insertvalue [2 x double] %t0, double %d1, 1
    ret [2 x double] %t1
    """

"""
    _dmma(a::Float64, b::Float64, c::NTuple{2, Float64})
        -> NTuple{2, Float64}

One warp-wide `D = A B + C` on 8 x 4 by 4 x 8 Float64 fragments; lane
`4g + t` holds `A[g, t]`, `B[t, g]` and `C[g, 2t:2t+1]` (zero based).
"""
@inline function _dmma(a::Float64, b::Float64, c::NTuple{2, Float64})
    return Base.llvmcall(DMMA_BODY, NTuple{2, Float64},
        Tuple{Float64, Float64, Float64, Float64}, a, b, c[1], c[2])
end

"""
    _dmma_rhs_width(k) -> Int

Rhs columns per block for `k` columns: the power of two from 8 to 64 that
covers `k`, capped at 64.
"""
_dmma_rhs_width(k::Integer) = clamp(nextpow(2, k), 8, 64)

"""
    _dmma_block_rows(BK) -> Int

Output rows per block at rhs width `BK`: 32 per warp down the rows, with
`BK ÷ min(BK, 32)` warps across the rhs.
"""
_dmma_block_rows(BK::Integer) = 32 * (8 ÷ (BK ÷ min(BK, 32)))

"""
    _dmma_step(acc, a_tile, b_tile, a0, b0, Val(ASTRIDE), Val(BSTRIDE),
               Val(FN)) -> acc

Accumulate one 4-deep step into a warp's `4 x FN` fragments; the lane's
four A values sit `ASTRIDE` apart from linear index `a0` of `a_tile`, its
`FN` B values `BSTRIDE` apart from `b0` of `b_tile`.
"""
@generated function _dmma_step(acc::NTuple{L, NTuple{2, Float64}}, a_tile,
    b_tile, a0::Int32, b0::Int32, ::Val{ASTRIDE}, ::Val{BSTRIDE},
    ::Val{FN}) where {L, ASTRIDE, BSTRIDE, FN}
    body = Expr[]
    for i in 1:4
        push!(body, :($(Symbol(:a, i)) =
            @inbounds a_tile[a0 + Int32($(ASTRIDE * (i - 1)))]))
    end
    results = Symbol[]
    for j in 1:FN
        b = Symbol(:b, j)
        push!(body, :($b =
            @inbounds b_tile[b0 + Int32($(BSTRIDE * (j - 1)))]))
        for i in 1:4
            f = 4 * (j - 1) + i
            c = Symbol(:c, f)
            push!(body, :($c = _dmma($(Symbol(:a, i)), $b, acc[$f])))
            push!(results, c)
        end
    end
    return quote
        Base.@_inline_meta
        $(body...)
        return ($(results...),)
    end
end

"""
    _dmma_store!(out, acc, group, tig, row0, col0, rows, k, split)

Write a warp's `4 x FN` fragments, origin `(row0, col0)` zero based, into
`out[:, :, split]`, masked by `rows` and `k`.
"""
@generated function _dmma_store!(out, acc::NTuple{L, NTuple{2, Float64}},
    group::Int32, tig::Int32, row0::Int32, col0::Int32, rows::Int32,
    k::Int32, split::Int32) where {L}
    stores = Expr[]
    for f in 1:L, e in 1:2
        i = (f - 1) % 4
        j = (f - 1) ÷ 4
        push!(stores, quote
            row = row0 + group + Int32($(8 * i + 1))
            col = col0 + Int32(2) * tig + Int32($(8 * j + e))
            if row <= rows && col <= k
                @inbounds out[row, col, split] = acc[$f][$e]
            end
        end)
    end
    return quote
        Base.@_inline_meta
        $(stores...)
        return nothing
    end
end

"""
    _decode_tile!(tile, words, values, tid, word_row0, word_stop,
                  wr_count, column0, column_stop, ncols)

Decode `wr_count` word rows x `ncols` columns of packed words, from word
row `word_row0 + 1` and column `column0 + 1`, into the `[sample, SNP]`
tile; words past `word_stop` or `column_stop` decode to 0.
"""
@inline function _decode_tile!(tile, words::AbstractMatrix{UInt32},
    values::AbstractMatrix{Float64}, tid::Int32, word_row0::Int32,
    word_stop::Int32, wr_count::Int32, column0::Int32, column_stop::Int32,
    ncols::Int32)
    u = tid
    while u < wr_count * ncols
        j = u % ncols
        wr = u ÷ ncols
        column = column0 + j + Int32(1)
        word_row = word_row0 + wr + Int32(1)
        genotypes = ntuple(_ -> 0.0, Val(16))
        if column <= column_stop && word_row <= word_stop
            word = @inbounds words[word_row, column]
            genotypes = _decode_word(_genotype_lookup(values, column), word)
        end
        base = Int32(16) * wr
        Base.Cartesian.@nexprs 16 s -> begin
            @inbounds tile[base + Int32(s), j + Int32(1)] = genotypes[s]
        end
        u += Int32(256)
    end
    return nothing
end

"""
    _load_rhs_tile!(tile, X, tid, row0, row_stop, rows, rhs0, k, Val(BK))

Copy `X[row0 + 1 : row0 + rows, rhs0 + 1 : rhs0 + BK]` into `tile`, zero
past `row_stop` and `k`.
"""
@inline function _load_rhs_tile!(tile, X::AbstractMatrix{Float64},
    tid::Int32, row0::Int32, row_stop::Int32, rows::Int32, rhs0::Int32,
    k::Int32, ::Val{BK}) where {BK}
    u = tid
    while u < rows * Int32(BK)
        r = u % rows
        c = u ÷ rows
        row = row0 + r + Int32(1)
        col = rhs0 + c + Int32(1)
        value = row <= row_stop && col <= k ? (@inbounds X[row, col]) : 0.0
        @inbounds tile[r + Int32(1), c + Int32(1)] = value
        u += Int32(256)
    end
    return nothing
end

"""
    _aX_dmma_kernel!(out, words, X, values, m, n, k, split_columns, Val(BK))

Float64 tensor-core `A*X` kernel. A block of 8 warps covers
`_dmma_block_rows(BK)` samples x `BK` rhs columns over the SNP columns of
split `blockIdx().z`, `DMMA_BN` per stage; each warp owns 32 samples x
`min(BK, 32)` rhs columns.
"""
function _aX_dmma_kernel!(
    out::AbstractArray{Float64, 3}, words::AbstractMatrix{UInt32},
    X::AbstractMatrix{Float64}, values::AbstractMatrix{Float64}, m::Int32,
    n::Int32, k::Int32, split_columns::Int32, ::Val{BK},
) where {BK}
    WN = min(BK, 32)
    WARPS_M = 8 ÷ (BK ÷ WN)
    BM = 32 * WARPS_M
    FN = WN ÷ 8
    LDG = BM + 4
    LDX = DMMA_BN + 4
    g = CuDynamicSharedArray(Float64, (LDG, DMMA_BN))
    x = CuDynamicSharedArray(Float64, (LDX, BK), 8 * LDG * DMMA_BN)

    tid = Int32(threadIdx().x) - Int32(1)
    warp = tid ÷ Int32(32)
    lane = tid % Int32(32)
    group = lane >> Int32(2)
    tig = lane & Int32(3)
    row0 = (warp % Int32(WARPS_M)) * Int32(32)
    col0 = (warp ÷ Int32(WARPS_M)) * Int32(WN)
    sample0 = (Int32(blockIdx().x) - Int32(1)) * Int32(BM)
    rhs0 = (Int32(blockIdx().y) - Int32(1)) * Int32(BK)
    split = Int32(blockIdx().z)
    column_stop = min(split * split_columns, n)
    word_row0 = sample0 ÷ Int32(16)
    word_stop = cld(m, Int32(16))

    acc = ntuple(_ -> (0.0, 0.0), Val(4 * FN))
    column0 = (split - Int32(1)) * split_columns
    while column0 < column_stop
        _decode_tile!(g, words, values, tid, word_row0, word_stop,
            Int32(BM ÷ 16), column0, column_stop, Int32(DMMA_BN))
        _load_rhs_tile!(x, X, tid, column0, column_stop, Int32(LDX), rhs0, k,
            Val(BK))
        sync_threads()
        kk = Int32(0)
        while kk < Int32(DMMA_BN)
            acc = _dmma_step(acc, g, x,
                row0 + group + Int32(LDG) * (kk + tig) + Int32(1),
                kk + tig + Int32(LDX) * (col0 + group) + Int32(1),
                Val(8), Val(8 * LDX), Val(FN))
            kk += Int32(4)
        end
        sync_threads()
        column0 += Int32(DMMA_BN)
    end
    _dmma_store!(out, acc, group, tig, sample0 + row0, rhs0 + col0, m, k,
        split)
    return
end

"""
    _atX_dmma_kernel!(out, words, X, values, m, n, k, split_word_rows,
                      Val(BK))

Float64 tensor-core `transpose(A)*X` kernel. A block of 8 warps covers
`_dmma_block_rows(BK)` SNP columns x `BK` rhs columns over the word rows of
split `blockIdx().z`, `DMMA_T_BS` samples per stage; the `[sample, SNP]`
tile reads row major as `Aᵀ`.
"""
function _atX_dmma_kernel!(
    out::AbstractArray{Float64, 3}, words::AbstractMatrix{UInt32},
    X::AbstractMatrix{Float64}, values::AbstractMatrix{Float64}, m::Int32,
    n::Int32, k::Int32, split_word_rows::Int32, ::Val{BK},
) where {BK}
    WN = min(BK, 32)
    WARPS_M = 8 ÷ (BK ÷ WN)
    BR = 32 * WARPS_M
    FN = WN ÷ 8
    LDS = DMMA_T_BS + 4
    g = CuDynamicSharedArray(Float64, (LDS, BR))
    x = CuDynamicSharedArray(Float64, (LDS, BK), 8 * LDS * BR)

    tid = Int32(threadIdx().x) - Int32(1)
    warp = tid ÷ Int32(32)
    lane = tid % Int32(32)
    group = lane >> Int32(2)
    tig = lane & Int32(3)
    row0 = (warp % Int32(WARPS_M)) * Int32(32)
    col0 = (warp ÷ Int32(WARPS_M)) * Int32(WN)
    snp0 = (Int32(blockIdx().x) - Int32(1)) * Int32(BR)
    rhs0 = (Int32(blockIdx().y) - Int32(1)) * Int32(BK)
    split = Int32(blockIdx().z)
    word_stop = min(split * split_word_rows, cld(m, Int32(16)))
    sample_stop = min(Int32(16) * word_stop, m)

    acc = ntuple(_ -> (0.0, 0.0), Val(4 * FN))
    wr0 = (split - Int32(1)) * split_word_rows
    while wr0 < word_stop
        _decode_tile!(g, words, values, tid, wr0, word_stop,
            Int32(DMMA_T_BS ÷ 16), snp0, n, Int32(BR))
        _load_rhs_tile!(x, X, tid, Int32(16) * wr0, sample_stop, Int32(LDS),
            rhs0, k, Val(BK))
        sync_threads()
        kk = Int32(0)
        while kk < Int32(DMMA_T_BS)
            acc = _dmma_step(acc, g, x,
                kk + tig + Int32(LDS) * (row0 + group) + Int32(1),
                kk + tig + Int32(LDS) * (col0 + group) + Int32(1),
                Val(8 * LDS), Val(8 * LDS), Val(FN))
            kk += Int32(4)
        end
        sync_threads()
        wr0 += Int32(DMMA_T_BS ÷ 16)
    end
    _dmma_store!(out, acc, group, tig, snp0 + row0, rhs0 + col0, n, k,
        split)
    return
end

"""
    _uses_dmma(s::CuSnpArray, k) -> Bool

Return whether `s * X` with `k` rhs columns runs the Float64 tensor-core
kernel (enabled, Float64 and `k >= DMMA_MIN_RHS`).
"""
_uses_dmma(::CuSnpArray, ::Integer) = false
_uses_dmma(::CuSnpArray{Float64}, k::Integer) =
    k >= DMMA_MIN_RHS && _tensor_cores_enabled()

"""
    _uses_dmma_t(s::CuSnpArray, k) -> Bool

Return whether `transpose(s) * X` with `k` rhs columns runs the Float64
tensor-core kernel (enabled, Float64 and `k >= DMMA_MIN_RHS`).
"""
_uses_dmma_t(::CuSnpArray, ::Integer) = false
_uses_dmma_t(::CuSnpArray{Float64}, k::Integer) =
    k >= DMMA_MIN_RHS && _tensor_cores_enabled()

"""
    _dmma_mul!(out::CuMatrix{Float64}, s::CuSnpArray{Float64},
               X::CuMatrix{Float64}) -> out

`out = s * X` on FP64 tensor cores, which round to nearest, so the
fragments accumulate across the whole reduction.
"""
function _dmma_mul!(
    out::CuMatrix{Float64}, s::CuSnpArray{Float64}, X::CuMatrix{Float64},
)
    m, n = size(s)
    k = size(X, 2)
    BK = _dmma_rhs_width(k)
    BM = _dmma_block_rows(BK)
    row_blocks = cld(m, BM)
    rhs_blocks = cld(k, BK)
    splits = _splits(row_blocks * rhs_blocks, n, DMMA_BN)
    split_columns = DMMA_BN * cld(cld(n, splits), DMMA_BN)
    splits = cld(n, split_columns)
    partials = splits == 1 ? reshape(out, m, k, 1) :
        CuArray{Float64, 3}(undef, m, k, splits)
    shmem = 8 * ((BM + 4) * DMMA_BN + (DMMA_BN + 4) * BK)
    _launch_wmma!(_aX_dmma_kernel!, (partials, s.data, X, s.values,
        Int32(m), Int32(n), Int32(k), Int32(split_columns), Val(BK)),
        (row_blocks, rhs_blocks, splits), shmem)
    splits == 1 || _reduce_splits!(out, partials, splits)
    return out
end

"""
    _dmma_t_mul!(out::CuMatrix{Float64}, s::CuSnpArray{Float64},
                 X::CuMatrix{Float64}) -> out

`out = transpose(s) * X` on FP64 tensor cores, split over word rows as in
the tiled transpose.
"""
function _dmma_t_mul!(
    out::CuMatrix{Float64}, s::CuSnpArray{Float64}, X::CuMatrix{Float64},
)
    m, n = size(s)
    k = size(X, 2)
    BK = _dmma_rhs_width(k)
    BR = _dmma_block_rows(BK)
    row_blocks = cld(n, BR)
    rhs_blocks = cld(k, BK)
    word_rows = cld(m, 16)
    step = DMMA_T_BS ÷ 16
    splits = _splits(row_blocks * rhs_blocks, word_rows, step)
    split_word_rows = step * cld(cld(word_rows, splits), step)
    splits = cld(word_rows, split_word_rows)
    partials = splits == 1 ? reshape(out, n, k, 1) :
        CuArray{Float64, 3}(undef, n, k, splits)
    shmem = 8 * (DMMA_T_BS + 4) * (BR + BK)
    _launch_wmma!(_atX_dmma_kernel!, (partials, s.data, X, s.values,
        Int32(m), Int32(n), Int32(k), Int32(split_word_rows), Val(BK)),
        (row_blocks, rhs_blocks, splits), shmem)
    splits == 1 || _reduce_splits!(out, partials, splits)
    return out
end
