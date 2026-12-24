"""
    _transpose_codes(x::UInt32) -> UInt32

Transpose the 4 x 4 matrix of 2-bit codes in `x`, from one byte per SNP to
one byte per sample.
"""
@inline function _transpose_codes(x::UInt32)
    # Swap across the diagonal of each 2 x 2 block, then swap the blocks.
    swap = (x ⊻ (x >>> 6)) & 0x00cc00cc
    x = x ⊻ swap ⊻ (swap << 6)
    swap = (x ⊻ (x >>> 12)) & 0x0000f0f0
    return x ⊻ swap ⊻ (swap << 12)
end

"""
    _lookup_transpose!(blk, row_span, packed, rows, column_first, nblk)

Write, for samples `rows` (`first(rows) ≡ 1 (mod 4)`) and the `nblk` blocks
of four SNP columns starting at `column_first`, one byte per (block, sample)
holding that sample's four codes, at `blk[(b - 1) * row_span + row]`.
Columns past `size(packed, 2)` read as code 0.
"""
function _lookup_transpose!(
    blk::Vector{UInt8},
    row_span::Int,
    packed::Matrix{UInt8},
    rows::UnitRange{Int},
    column_first::Int,
    nblk::Int,
)
    n = size(packed, 2)
    row_first = first(rows)
    row_last = last(rows)
    byte_first = ((row_first - 1) >>> 2) + 1
    byte_last = ((row_last - 1) >>> 2) + 1
    @inbounds for b in 1:nblk
        j0 = column_first + 4(b - 1)
        base = (b - 1) * row_span + row_first - 1
        for q in byte_first:byte_last
            x = UInt32(packed[q, j0])
            j0 + 1 <= n && (x |= UInt32(packed[q, j0 + 1]) << 8)
            j0 + 2 <= n && (x |= UInt32(packed[q, j0 + 2]) << 16)
            j0 + 3 <= n && (x |= UInt32(packed[q, j0 + 3]) << 24)
            x = _transpose_codes(x)
            position = base + 4(q - byte_first)
            blk[position + 1] = x % UInt8
            blk[position + 2] = (x >>> 8) % UInt8
            blk[position + 3] = (x >>> 16) % UInt8
            blk[position + 4] = (x >>> 24) % UInt8
        end
    end
    return blk
end

"""
    _lookup_weights(values, column, n) -> NTuple{4, T}

Return the four genotype values of SNP `column`, or zeros past `n`.
"""
@inline function _lookup_weights(
    values::Matrix{T},
    column::Int,
    n::Int,
) where T <: SIMD_FLOAT
    column <= n || return (zero(T), zero(T), zero(T), zero(T))
    return @inbounds (values[1, column], values[2, column],
                      values[3, column], values[4, column])
end

"""
    _lookup_build_tables!(workspace, stage_offset, n, rhs, values,
        column_first, blocks, layout, ::Val{W}, ::Val{NV})

Fill, for `blocks` of the chunk starting at SNP `column_first` and every rhs
slice `s` of width `S = NV * W`, the 256 table rows `workspace[s *
slice_stride + ((b - 1) * 256 + code) * S + t] = Σ_l values[code_l + 1, j_l]
* rhs[j_l, s * S + t]` over the four SNPs `j_l` of block `b`, zero past
`size(rhs, 2)` or SNP `n`. The four rhs rows are staged in `workspace` from
`stage_offset`, converted to `T`.
"""
function _lookup_build_tables!(
    workspace::Vector{T},
    stage_offset::Int,
    n::Int,
    rhs::StridedMatrix{<:SIMD_FLOAT},
    values::Matrix{T},
    column_first::Int,
    blocks::UnitRange{Int},
    layout::LookupLayout,
    ::Val{W},
    ::Val{NV},
) where {T <: SIMD_FLOAT, W, NV}
    tables = workspace
    stage = workspace
    k_padded = layout.k_padded
    slice_stride = layout.slice_stride
    slice = NV * W
    k = size(rhs, 2)
    @inbounds for b in blocks
        j0 = column_first + 4(b - 1)
        for l in 0:3
            j = j0 + l
            offset = stage_offset + l * k_padded
            for t in 1:k
                stage[offset + t] = j <= n ? T(rhs[j, t]) : zero(T)
            end
            for t in (k + 1):k_padded
                stage[offset + t] = zero(T)
            end
        end
        w0 = _lookup_weights(values, j0, n)
        w1 = _lookup_weights(values, j0 + 1, n)
        w2 = _lookup_weights(values, j0 + 2, n)
        w3 = _lookup_weights(values, j0 + 3, n)
        table_base = (b - 1) * 256 * slice
        for code in 0:255
            a0 = Vec{W, T}(w0[(code & 3) + 1])
            a1 = Vec{W, T}(w1[((code >>> 2) & 3) + 1])
            a2 = Vec{W, T}(w2[((code >>> 4) & 3) + 1])
            a3 = Vec{W, T}(w3[((code >>> 6) & 3) + 1])
            for s0 in 0:slice:(k_padded - 1)
                row_base = (s0 ÷ slice) * slice_stride + table_base +
                           code * slice - s0
                for v in (s0 + 1):W:(s0 + slice)
                    u0 = stage[VecRange{W}(stage_offset + v)]
                    u1 = stage[VecRange{W}(stage_offset + k_padded + v)]
                    u2 = stage[VecRange{W}(stage_offset + 2k_padded + v)]
                    u3 = stage[VecRange{W}(stage_offset + 3k_padded + v)]
                    tables[VecRange{W}(row_base + v)] = muladd(
                        a3, u3, muladd(a2, u2, muladd(a1, u1, a0 * u0)))
                end
            end
        end
    end
    return tables
end

"""
    _lookup_store!(x, offset, vectors::NTuple{NV, Vec{W, T}})

Store `vectors` into consecutive `W`-vectors of `x` starting after `offset`.
"""
@inline function _lookup_store!(
    x::Vector{T},
    offset::Int,
    vectors::NTuple{NV, Vec{W, T}},
) where {T <: SIMD_FLOAT, W, NV}
    @inbounds for j in 1:NV
        x[VecRange{W}(offset + (j - 1) * W + 1)] = vectors[j]
    end
    return x
end

"""
    _lookup_add(accumulators::NTuple{NV, Vec{W, T}}, x, offset)

Return `accumulators` plus the `NV` consecutive `W`-vectors of `x` starting
after `offset`.
"""
@inline function _lookup_add(
    accumulators::NTuple{NV, Vec{W, T}},
    x::Vector{T},
    offset::Int,
) where {T <: SIMD_FLOAT, W, NV}
    return ntuple(
        j -> accumulators[j] +
             @inbounds(x[VecRange{W}(offset + (j - 1) * W + 1)]),
        Val(NV),
    )
end

"""
    _lookup_load_rows(x, offset, ::Val{ROWS}, ::Val{NV}, ::Val{W})

Load `ROWS` consecutive rows of `NV` `W`-vectors of `x` starting after
`offset`.
"""
@inline function _lookup_load_rows(
    x::Vector{T},
    offset::Int,
    ::Val{ROWS},
    count::Val{NV},
    width::Val{W},
) where {T <: SIMD_FLOAT, ROWS, NV, W}
    return ntuple(
        i -> _load_vectors(x, offset + (i - 1) * NV * W, count, width),
        Val(ROWS),
    )
end

"""
    _lookup_add_rows(accumulators, tables, table_offset, blk, position)

Return each row `i` of `accumulators` plus the row of the table after
`table_offset` that code `blk[position + i]` selects.
"""
@inline function _lookup_add_rows(
    accumulators::NTuple{ROWS, NTuple{NV, Vec{W, T}}},
    tables::Vector{T},
    table_offset::Int,
    blk::Vector{UInt8},
    position::Int,
) where {T <: SIMD_FLOAT, ROWS, NV, W}
    return ntuple(
        i -> _lookup_add(
            accumulators[i], tables,
            table_offset + Int(@inbounds(blk[position + i])) * NV * W,
        ),
        Val(ROWS),
    )
end

"""
    _lookup_gather_rows!(workspace, tile_row, blk, sample, blocks,
        slice_offset, row_span, ::Val{ROWS}, ::Val{W}, ::Val{NV})

Add the table rows of `blocks` that `blk` selects for `ROWS` samples from
`sample` on to the rows of the tile starting after `tile_row`.
"""
@inline function _lookup_gather_rows!(
    workspace::Vector{T},
    tile_row::Int,
    blk::Vector{UInt8},
    sample::Int,
    blocks::UnitRange{Int},
    slice_offset::Int,
    row_span::Int,
    rows::Val{ROWS},
    width::Val{W},
    count::Val{NV},
) where {T <: SIMD_FLOAT, ROWS, W, NV}
    slice = NV * W
    accumulators = _lookup_load_rows(workspace, tile_row, rows, count, width)
    for b in blocks
        accumulators = _lookup_add_rows(
            accumulators, workspace, slice_offset + (b - 1) * 256 * slice,
            blk, (b - 1) * row_span + sample - 1,
        )
    end
    for i in 1:ROWS
        _lookup_store!(workspace, tile_row + (i - 1) * slice,
                       accumulators[i])
    end
    return workspace
end

"""
    _lookup_gather_tile!(workspace, tile_offset, blk, tile_rows, nblk,
        slice_offset, layout, ::Val{W}, ::Val{NV})

Set the row-major `length(tile_rows) x NV * W` tile at `tile_offset` to the
sum over the `nblk` blocks of the table rows selected by `blk` for samples
`tile_rows`, for the rhs slice whose tables start after `slice_offset`,
sweeping `layout.group` blocks per pass.
"""
function _lookup_gather_tile!(
    workspace::Vector{T},
    tile_offset::Int,
    blk::Vector{UInt8},
    tile_rows::UnitRange{Int},
    nblk::Int,
    slice_offset::Int,
    layout::LookupLayout,
    width::Val{W},
    count::Val{NV},
) where {T <: SIMD_FLOAT, W, NV}
    tile = workspace
    tables = workspace
    row_span = layout.row_span
    group = layout.group
    tile_first = first(tile_rows)
    nrows = length(tile_rows)
    slice = NV * W
    # Every vector of a sample is a chain of dependent additions, so samples
    # with 1 or 2 are summed together to keep the adders busy.
    rows_together = NV == 1 ? 4 : NV == 2 ? 2 : 1
    grouped_rows = NV <= 2 ? nrows - nrows % rows_together : 0
    @inbounds for i in 1:(nrows * slice)
        tile[tile_offset + i] = zero(T)
    end
    @inbounds for g0 in 1:group:nblk
        g1 = min(g0 + group - 1, nblk)
        for i in 1:rows_together:grouped_rows
            _lookup_gather_rows!(
                workspace, tile_offset + (i - 1) * slice, blk,
                tile_first + i - 1, g0:g1, slice_offset, row_span,
                Val(rows_together), width, count,
            )
        end
        for i in (grouped_rows + 1):nrows
            tile_row = tile_offset + (i - 1) * slice
            accumulators = _load_vectors(tile, tile_row, count, width)
            sample = tile_first + i - 1
            for b in g0:g1
                code = Int(blk[(b - 1) * row_span + sample])
                r = ((b - 1) * 256 + code) * slice + slice_offset
                accumulators = _lookup_add(accumulators, tables, r)
            end
            _lookup_store!(tile, tile_row, accumulators)
        end
    end
    return tile
end

"""
    _lookup_flush_tile!(out, workspace, tile_offset, tile_rows, tile_columns,
        lanes)

Add the leading `length(tile_columns)` lanes of each row of the
`length(tile_rows) x lanes` tile at `tile_offset` into
`out[tile_rows, tile_columns]`, converting each entry to `TO`.
"""
function _lookup_flush_tile!(
    out::StridedMatrix{TO},
    workspace::Vector{T},
    tile_offset::Int,
    tile_rows::UnitRange{Int},
    tile_columns::UnitRange{Int},
    lanes::Int,
) where {TO <: SIMD_FLOAT, T <: SIMD_FLOAT}
    tile = workspace
    tile_first = first(tile_rows)
    nrows = length(tile_rows)
    rhs_column = first(tile_columns)
    @inbounds for t in 1:length(tile_columns)
        column = rhs_column + t - 1
        for i in 1:nrows
            out[tile_first + i - 1, column] +=
                TO(tile[tile_offset + (i - 1) * lanes + t])
        end
    end
    return out
end

"""
    _snparray_AX_lookup_gather_task!(out, packed, workspace, tile_offset, blk,
        rows, column_first, nblk, layout, ::Val{W}, ::Val{NV})

Run one gather task of the lookup-table `A*X` kernel: transpose the codes
of samples `rows` for the chunk of `nblk` blocks starting at SNP
`column_first`, then for every `NV * W`-wide rhs slice and
`LOOKUP_ROW_TILE`-row tile, gather the table rows and add them into `out`.
"""
function _snparray_AX_lookup_gather_task!(
    out::StridedMatrix{<:SIMD_FLOAT},
    packed::Matrix{UInt8},
    workspace::Vector{T},
    tile_offset::Int,
    blk::Vector{UInt8},
    rows::UnitRange{Int},
    column_first::Int,
    nblk::Int,
    layout::LookupLayout,
    width::Val{W},
    count::Val{NV},
) where {T <: SIMD_FLOAT, W, NV}
    slice_stride = layout.slice_stride
    row_last = last(rows)
    slice = NV * W
    k = size(out, 2)
    _lookup_transpose!(blk, layout.row_span, packed, rows, column_first, nblk)
    for rhs_column in 1:slice:k
        tile_columns = rhs_column:min(rhs_column + slice - 1, k)
        slice_offset = ((rhs_column - 1) ÷ slice) * slice_stride
        for tile_first in first(rows):LOOKUP_ROW_TILE:row_last
            tile_rows =
                tile_first:min(tile_first + LOOKUP_ROW_TILE - 1, row_last)
            _lookup_gather_tile!(
                workspace, tile_offset, blk, tile_rows, nblk, slice_offset,
                layout, width, count,
            )
            _lookup_flush_tile!(
                out, workspace, tile_offset, tile_rows, tile_columns, slice,
            )
        end
    end
    return out
end
