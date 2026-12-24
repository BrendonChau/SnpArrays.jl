struct SnpLinAlg{T} <: AbstractMatrix{T}
    s::SnpArray
    model::Union{Val{1}, Val{2}, Val{3}}
    center::Bool
    scale::Bool
    impute::Bool
    μ::Vector{T}
    σinv::Vector{T}
    values::Matrix{T}
    # Packing workspace for the register-tiled matrix products, one slice
    # per spawned task. Resized on the first product of a given shape and
    # reused after, so a repeated product allocates nothing here.
    panel::Vector{T}
    # Transposed genotype codes (one byte per sample and 4-SNP block) for
    # the lookup-table `A*X` kernel; same lifetime as `panel`.
    blk::Vector{UInt8}
    # Guards `panel` and `blk`, which every matrix product writes.
    lock::ReentrantLock
end

"""
    AbstractSnpLinAlg

A `SnpLinAlg` or a one- or two-dimensional view of one.
"""
AbstractSnpLinAlg = Union{SnpLinAlg, SubArray{T, 1, SnpLinAlg{T}},
    SubArray{T, 2, SnpLinAlg{T}}} where T

"""
    SnpLinAlg{T}(s; model=ADDITIVE_MODEL, center=false, scale=false,
                 impute=true)

Wrap a `SnpArray` for direct linear algebra without materializing its genotypes.
Missing genotypes use the column mean before centering and scaling when
`impute=true`, and use `NaN` otherwise.

# Arguments
- `s`: a `SnpArray`
- `model`: `ADDITIVE_MODEL`, `DOMINANT_MODEL`, or `RECESSIVE_MODEL`
- `center`: center each column when `true`
- `scale`: scale each column to unit standard deviation when `true`
- `impute`: replace missing genotypes with the column mean when `true`
"""
function SnpLinAlg{T}(
    s::SnpArray;
    model = ADDITIVE_MODEL,
    center::Bool = false,
    scale::Bool = false,
    impute::Bool = true,
) where T <: AbstractFloat
    model in (ADDITIVE_MODEL, DOMINANT_MODEL, RECESSIVE_MODEL) ||
        throw(ArgumentError("unrecognized model $model"))
    means = Vector{T}(undef, size(s, 2))
    inverse_standard_deviations = Vector{T}(undef, size(s, 2))
    values = Matrix{T}(undef, 4, size(s, 2))
    _fill_statistics!(means, inverse_standard_deviations, values, s, model,
                      center, scale, impute)
    return SnpLinAlg{T}(s, model, center, scale, impute, means,
                        inverse_standard_deviations, values, T[], UInt8[],
                        ReentrantLock())
end

"""
    SnpLinAlg{T}(block; kwargs...)

Wrap a copy of the columns of `block`, a view of all rows and a contiguous
column range of a `SnpArray`. The copy is held in memory, so later changes
to the parent do not reach the result.
"""
function SnpLinAlg{T}(
    block::SubArray{UInt8, 2, SnpArray,
                    <:Tuple{Base.Slice, AbstractUnitRange{<:Integer}}};
    kwargs...,
) where T <: AbstractFloat
    columns = parentindices(block)[2]
    copied = SnpArray(undef, size(block, 1), length(columns))
    copyto!(copied.data, view(parent(block).data, :, columns))
    return SnpLinAlg{T}(copied; kwargs...)
end

"""
    _fill_statistics!(means, inverse_standard_deviations, values, s, model,
        center, scale, impute) -> values

Recompute `means`, `inverse_standard_deviations`, and `values` in place
from the genotype counts of `s`.
"""
function _fill_statistics!(
    means::Vector{T},
    inverse_standard_deviations::Vector{T},
    values::Matrix{T},
    s::AbstractSnpArray,
    model::Union{Val{1}, Val{2}, Val{3}},
    center::Bool,
    scale::Bool,
    impute::Bool,
) where T <: AbstractFloat
    mean!(means, s; dims=1, model=model)
    @inbounds @simd for column in eachindex(means)
        column_mean = means[column]
        variance = model == ADDITIVE_MODEL ?
                   column_mean * (one(T) - column_mean / T(2)) :
                   column_mean * (one(T) - column_mean)
        standard_deviation = sqrt(variance)
        inverse_standard_deviations[column] =
            standard_deviation > zero(T) ? inv(standard_deviation) : one(T)
    end
    _fill_genotype_values!(values, means, inverse_standard_deviations, model,
                           center, scale, impute)
    return values
end

"""
    _refill_statistics!(sla::SnpLinAlg) -> sla

Recompute `sla.μ`, `sla.σinv`, and `sla.values` from `sla.s`; the caller
must zero `sla.s.columncounts` first if the data changed.
"""
function _refill_statistics!(sla::SnpLinAlg{T}) where T <: AbstractFloat
    _fill_statistics!(sla.μ, sla.σinv, sla.values, sla.s, sla.model,
                      sla.center, sla.scale, sla.impute)
    return sla
end

function _fill_genotype_values!(
    values::AbstractMatrix{T},
    means::AbstractVector{T},
    inverse_standard_deviations::AbstractVector{T},
    model::Union{Val{1}, Val{2}, Val{3}},
    center::Bool,
    scale::Bool,
    impute::Bool,
) where T <: AbstractFloat
    @inbounds for column in axes(values, 2)
        transformed = _transformed_genotype_values(
            T, means[column], inverse_standard_deviations[column], model,
            center, scale, impute,
        )
        for code in 1:4
            values[code, column] = transformed[code]
        end
    end
    return values
end

Base.size(sla::SnpLinAlg) = size(sla.s)
Base.size(sla::SnpLinAlg, dimension::Integer) = size(sla.s, dimension)
Base.eltype(::SnpLinAlg{T}) where T = T

@inline function Base.getindex(sla::SnpLinAlg, row::Int, column::Int)
    code = getindex(sla.s, row, column)
    return @inbounds sla.values[Int(code) + 1, column]
end

"""
    _column_sums_of_squares(sla::SnpLinAlg{T}) -> Vector{T}

Return the sum of squared entries of each column of `sla`: its four
transformed genotype values, squared and weighted by their counts. A code
that never occurs contributes nothing, so its `NaN` value under
`impute=false` does not reach the sum.
"""
function _column_sums_of_squares(sla::SnpLinAlg{T}) where T <: AbstractFloat
    column_counts = _counts(sla.s, 1)
    values = sla.values
    result = zeros(T, size(sla, 2))
    @inbounds for column in axes(values, 2)
        total = zero(T)
        for code in 1:4
            count = column_counts[code, column]
            if count > 0
                total += T(count) * abs2(values[code, column])
            end
        end
        result[column] = total
    end
    return result
end

"""
    _row_sums_of_squares(sla::SnpLinAlg{T}) -> Vector{T}

Return the sum of squared entries of each row of `sla`: the product with a
vector of ones of the operator whose four values per column are those of
`sla`, squared.
"""
function _row_sums_of_squares(sla::SnpLinAlg{T}) where T <: AbstractFloat
    squared = SnpLinAlg{T}(sla.s, sla.model, sla.center, sla.scale,
                           sla.impute, sla.μ, sla.σinv, abs2.(sla.values),
                           T[], UInt8[], ReentrantLock())
    return squared * ones(T, size(sla, 2))
end

"""
    sum(abs2, sla::SnpLinAlg; dims=:)

Sum of the squared entries of `sla`. For `dims = 1` (a `1 x n` matrix) and
`dims = :` the result comes from the genotype counts of each column, four
terms per column, and reads no genotype once those counts are cached. For
`dims = 2` (an `m x 1` matrix) it is one matrix-vector product. Any other
`dims` uses the generic reduction.
"""
function Base.sum(
    ::typeof(abs2),
    sla::SnpLinAlg{T};
    dims = :,
) where T <: AbstractFloat
    if dims === Colon()
        return sum(_column_sums_of_squares(sla))
    elseif dims == 1
        return reshape(_column_sums_of_squares(sla), 1, :)
    elseif dims == 2
        return reshape(_row_sums_of_squares(sla), :, 1)
    end
    return invoke(sum, Tuple{typeof(abs2), AbstractArray}, abs2, sla;
                  dims = dims)
end

"""
    Base.copyto!(destination, source)

Copy a `SnpLinAlg` or one of its views to a floating-point vector or matrix.
"""
function Base.copyto!(
    destination::AbstractVecOrMat{T},
    source::AbstractSnpLinAlg,
) where T <: AbstractFloat
    size(destination) == size(source) || throw(DimensionMismatch(
        "destination has size $(size(destination)); expected $(size(source))",
    ))
    for index in eachindex(destination, source)
        @inbounds destination[index] = source[index]
    end
    return destination
end

"""
    Base.convert(T, source)

Convert a `SnpLinAlg` or one of its views to an array with the same shape.
"""
Base.convert(::Type{T}, source::AbstractSnpLinAlg) where T <: Array = T(source)
Array{T, N}(source::AbstractSnpLinAlg) where {T, N} =
    copyto!(Array{T, N}(undef, size(source)), source)
