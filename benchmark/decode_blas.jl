# Compare the SnpLinAlg products A*X and Aᵀ*Y with decoding blocks of variants
# to dense matrices and calling BLAS gemm, on a PLINK bed file.
#
#     julia -t N --project=benchmark benchmark/decode_blas.jl \
#       [bed] [ks] [block] [results_dir]
#
# Each product is timed with BenchmarkTools (one untimed call, then 3 samples)
# and the minimum is reported, so compilation is excluded; the decode and gemm
# seconds come from one further call. The report is also written to a
# timestamped markdown file in `results_dir`. An empty string selects the
# default of an argument.
# Defaults: bed = the 8192 x 49152 genotypes `load_genotypes` in `common.jl`
# simulates under `tempdir()` (reused once written), ks = 4,16,32,128 (comma
# separated right-hand-side counts), block = 64 variants per decoded block,
# results_dir = `results/` next to this script.
using LinearAlgebra
using Printf
using Random
using SnpArrays
include(joinpath(@__DIR__, "common.jl"))

const BED = argument(1, "")
const KS = parse.(Int, split(argument(2, "4,16,32,128"), ','))
const BLOCK = parse(Int, argument(3, "64"))
const RESULTS_DIR = argument(4, joinpath(@__DIR__, "results"))

"""
    TIMING_TABLE

Columns of the timing table.
"""
const TIMING_TABLE = Table(
    ["Type", "Product", "k", "Path", "seconds", "GFMA/s", "decode seconds",
     "gemm seconds"],
    [7, 7, 4, 13, 8, 8, 14, 12],
    [false, false, true, false, true, true, true, true],
)

"""
    CHECKSUM_TABLE

Columns of the checksum table.
"""
const CHECKSUM_TABLE = Table(
    ["Type", "Product", "k", "sum(abs2) SnpLinAlg", "sum(abs2) decode + gemm",
     "max abs difference"],
    [7, 7, 4, 24, 24, 18],
    [false, false, true, true, true, true],
)

"""
    print_header(io, bed, m, n)

Print the environment facts as a markdown table.
"""
function print_header(io::IO, bed::AbstractString, m::Int, n::Int)
    libraries = join(basename.(getfield.(BLAS.get_config().loaded_libs,
                                         :libname)), ", ")
    print_environment(io)
    print_fact(io, "BLAS.vendor", BLAS.vendor())
    print_fact(io, "BLAS.get_config", libraries)
    print_fact(io, "BLAS threads", BLAS.get_num_threads())
    print_fact(io, "bed", bed)
    print_fact(io, "m, n", "m = $(m), n = $(n)")
    print_fact(io, "ks", join(KS, ","))
    print_fact(io, "block", BLOCK)
    return nothing
end

"""
    fill_table!(table, values, column) -> table

Fill the 4×256 `table` so that column `b + 1` holds the values of the four
2-bit genotype codes packed in byte `b`, for variant `column` of `values`.
"""
function fill_table!(
    table::AbstractMatrix{T},
    values::Matrix{T},
    column::Int,
) where T
    for byte in 0:255, slot in 0:3
        code = (byte >> (2 * slot)) & 0x03
        table[slot + 1, byte + 1] = values[code + 1, column]
    end
    return table
end

"""
    decode_columns!(D, table, data, values, m, offset, locals)

Decode variants `offset .+ locals` of the packed genotypes `data` into
columns `locals` of `D`, through `table` as per-variant workspace.
"""
function decode_columns!(
    D::Matrix{T},
    table::AbstractMatrix{T},
    data::Matrix{UInt8},
    values::Matrix{T},
    m::Int,
    offset::Int,
    locals::UnitRange{Int},
) where T
    full_bytes = m >> 2
    remainder = m - 4 * full_bytes
    for column in locals
        variant = offset + column
        fill_table!(table, values, variant)
        @inbounds for byte_index in 1:full_bytes
            entry = Int(data[byte_index, variant]) + 1
            row = 4 * (byte_index - 1)
            for slot in 1:4
                D[row + slot, column] = table[slot, entry]
            end
        end
        # The last byte holds only `remainder` samples when 4 ∤ m.
        if remainder > 0
            entry = Int(data[full_bytes + 1, variant]) + 1
            for slot in 1:remainder
                D[4 * full_bytes + slot, column] = table[slot, entry]
            end
        end
    end
    return nothing
end

"""
    decode_block!(D, tables, operator, block)

Decode variants `block` of `operator` into the leading columns of `D`, one
task and one slice of `tables` per contiguous chunk of columns.
"""
function decode_block!(
    D::Matrix{T},
    tables::Array{T, 3},
    operator::SnpLinAlg{T},
    block::UnitRange{Int},
) where T
    data = operator.s.data
    m = operator.s.m
    width = length(block)
    size(D, 1) == m && size(D, 2) >= width ||
        throw(DimensionMismatch("D is too small for the block"))
    size(data, 1) == (m + 3) >> 2 && last(block) <= size(data, 2) ||
        throw(DimensionMismatch("block exceeds the packed genotypes"))
    tasks = min(size(tables, 3), width)
    offset = first(block) - 1
    @sync for task in 1:tasks
        locals = (((task - 1) * width) ÷ tasks + 1):((task * width) ÷ tasks)
        Threads.@spawn decode_columns!(
            D, view(tables, :, :, task), data, operator.values, m, offset,
            locals,
        )
    end
    return nothing
end

"""
    decode_blas_AX!(AX, D, tables, operator, X) -> (decode, gemm)

Overwrite `AX` with `operator * X` by decoding blocks of `size(D, 2)` variants
and accumulating with gemm; return the seconds spent in each phase.
"""
function decode_blas_AX!(
    AX::Matrix{T},
    D::Matrix{T},
    tables::Array{T, 3},
    operator::SnpLinAlg{T},
    X::Matrix{T},
) where T
    n = size(operator, 2)
    decode_ns = UInt64(0)
    gemm_ns = UInt64(0)
    fill!(AX, zero(T))
    for start in 1:size(D, 2):n
        block = start:min(start + size(D, 2) - 1, n)
        t0 = time_ns()
        decode_block!(D, tables, operator, block)
        t1 = time_ns()
        mul!(AX, view(D, :, 1:length(block)), view(X, block, :), one(T),
             one(T))
        t2 = time_ns()
        decode_ns += t1 - t0
        gemm_ns += t2 - t1
    end
    return decode_ns / 1e9, gemm_ns / 1e9
end

"""
    decode_blas_AtY!(AtY, D, tables, operator, Y) -> (decode, gemm)

Overwrite `AtY` with `transpose(operator) * Y` by decoding blocks of
`size(D, 2)` variants and calling gemm; return the seconds spent in each phase.
"""
function decode_blas_AtY!(
    AtY::Matrix{T},
    D::Matrix{T},
    tables::Array{T, 3},
    operator::SnpLinAlg{T},
    Y::Matrix{T},
) where T
    n = size(operator, 2)
    decode_ns = UInt64(0)
    gemm_ns = UInt64(0)
    for start in 1:size(D, 2):n
        block = start:min(start + size(D, 2) - 1, n)
        t0 = time_ns()
        decode_block!(D, tables, operator, block)
        t1 = time_ns()
        mul!(view(AtY, block, :),
             transpose(view(D, :, 1:length(block))), Y)
        t2 = time_ns()
        decode_ns += t1 - t0
        gemm_ns += t2 - t1
    end
    return decode_ns / 1e9, gemm_ns / 1e9
end

"""
    print_row(io, ::Type{T}, product, k, path, seconds, fmas, phases)

Print one row of the timing table; `phases` is the decode and gemm seconds,
or `nothing` for a path without phases.
"""
function print_row(
    io::IO,
    ::Type{T},
    product::AbstractString,
    k::Int,
    path::AbstractString,
    seconds::Float64,
    fmas::Float64,
    phases::Union{Nothing, Tuple{Float64, Float64}},
) where T
    decode = phases === nothing ? "" : @sprintf("%.4f", phases[1])
    gemm = phases === nothing ? "" : @sprintf("%.4f", phases[2])
    print_table_row(
        io, TIMING_TABLE, string(T), product, string(k), path,
        @sprintf("%.4f", seconds), @sprintf("%.2f", fmas / seconds / 1e9),
        decode, gemm,
    )
    return nothing
end

"""
    checksum_row(::Type{T}, product, k, direct, decoded) -> String

Return the checksum table row holding `sum(abs2, out)` of both paths and
their maximum absolute difference.
"""
function checksum_row(
    ::Type{T},
    product::AbstractString,
    k::Int,
    direct::Matrix{T},
    decoded::Matrix{T},
) where T
    difference = zero(T)
    for index in eachindex(direct, decoded)
        difference = max(difference, abs(direct[index] - decoded[index]))
    end
    return table_row(
        CHECKSUM_TABLE, string(T), "`$(product)`", string(k),
        @sprintf("%.17g", sum(abs2, direct)),
        @sprintf("%.17g", sum(abs2, decoded)), @sprintf("%.3g", difference),
    )
end

"""
    run_type(io, ::Type{T}, G) -> Vector{String}

Print the timing rows of both products and both paths for element type `T`
at every k and return their checksum rows.
"""
function run_type(io::IO, ::Type{T}, G::SnpArray) where T <: AbstractFloat
    m, n = size(G)
    operator = SnpLinAlg{T}(G; center = true, scale = true, impute = true)
    D = zeros(T, m, BLOCK)
    tables = zeros(T, 4, 256, Threads.nthreads())
    checksums = String[]
    for k in KS
        X = randn(Xoshiro(1), T, n, k)
        Y = randn(Xoshiro(2), T, m, k)
        AX = zeros(T, m, k)
        AtY = zeros(T, n, k)
        AX_decoded = zeros(T, m, k)
        AtY_decoded = zeros(T, n, k)
        fmas = Float64(m) * n * k

        seconds = benchmark_call(mul!, AX, operator, X; samples = 3)[1]
        print_row(io, T, "A*X", k, "SnpLinAlg", seconds, fmas, nothing)
        seconds = benchmark_call(decode_blas_AX!, AX_decoded, D, tables,
                                 operator, X; samples = 3)[1]
        phases = decode_blas_AX!(AX_decoded, D, tables, operator, X)
        print_row(io, T, "A*X", k, "decode + gemm", seconds, fmas, phases)

        seconds = benchmark_call(mul!, AtY, transpose(operator), Y;
                                 samples = 3)[1]
        print_row(io, T, "Aᵀ*Y", k, "SnpLinAlg", seconds, fmas, nothing)
        seconds = benchmark_call(decode_blas_AtY!, AtY_decoded, D, tables,
                                 operator, Y; samples = 3)[1]
        phases = decode_blas_AtY!(AtY_decoded, D, tables, operator, Y)
        print_row(io, T, "Aᵀ*Y", k, "decode + gemm", seconds, fmas, phases)

        push!(checksums, checksum_row(T, "A*X", k, AX, AX_decoded))
        push!(checksums, checksum_row(T, "Aᵀ*Y", k, AtY, AtY_decoded))
    end
    return checksums
end

function main()
    BLOCK > 0 || throw(ArgumentError("block must be positive"))
    all(>(0), KS) || throw(ArgumentError("every k must be positive"))
    BLAS.set_num_threads(Threads.nthreads())
    path = report_path(
        RESULTS_DIR, "decode_blas_$(Sys.CPU_NAME)_t$(Threads.nthreads())",
    )
    io = open(path, "w")
    emit(io, "# `decode_blas.jl` on $(Sys.CPU_NAME)")
    emit(io, "")
    emit(io, "## Environment")
    emit(io, "")
    bed = bed_or_default(io, BED)
    G = SnpArray(bed)
    print_header(io, bed, size(G, 1), size(G, 2))
    emit(io, "")
    emit(io, "## Timings")
    emit(io, "")
    emit(io, "Minimum of 3 samples after one untimed call; decode and gemm " *
             "seconds from one further call.")
    emit(io, "")
    print_table_header(io, TIMING_TABLE)
    checksums = String[]
    for T in (Float32, Float64)
        append!(checksums, run_type(io, T, G))
    end
    emit(io, "")
    emit(io, "## Checksums")
    emit(io, "")
    print_table_header(io, CHECKSUM_TABLE)
    for row in checksums
        emit(io, row)
    end
    print_peak_rss(io)
    close(io)
    println(path)
    return nothing
end

main()
