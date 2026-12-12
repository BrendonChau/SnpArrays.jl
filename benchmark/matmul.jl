# Time the SnpLinAlg matrix products A*X and Aᵀ*X with k right-hand sides on a
# PLINK bed file.
#
#     julia -t N --project=benchmark benchmark/matmul.jl [bed] [k] [results_dir]
#
# Each product runs once on the file, after a warm-up run of the same
# products on simulated genotypes with the same m and at least 64 SNPs
# (`warmup_genotypes` in `common.jl`); the compile seconds that `@timed`
# measures during the timed run are listed as a check and should read about 0.
# The report is also written to a timestamped markdown file in `results_dir`. An
# empty string selects the default of an argument.
# Defaults: bed = the 8192 x 49152 genotypes `load_genotypes` in `common.jl`
# simulates under `tempdir()` (reused once written), k = 128, results_dir =
# `results/` next to this script.
using LinearAlgebra
using Printf
using Random
using SnpArrays
include(joinpath(@__DIR__, "common.jl"))

const BED = argument(1, "")
const K = parse(Int, argument(2, "128"))
const RESULTS_DIR = argument(3, joinpath(@__DIR__, "results"))

"""
    TIMING_TABLE

Columns of the timing table.
"""
const TIMING_TABLE = Table(
    ["Type", "Product", "k", "Variant", "seconds", "compile seconds",
     "GFMA/s"],
    [15, 7, 4, 21, 8, 15, 8],
    [false, false, true, false, true, true, true],
)

"""
    CHECKSUM_TABLE

Columns of the checksum table.
"""
const CHECKSUM_TABLE = Table(
    ["Type", "Product", "sum(abs2)"], [15, 7, 24], [false, false, true],
)

"""
    print_header(io, bed, m, n)

Print the environment facts as a markdown table.
"""
function print_header(io::IO, bed::AbstractString, m::Int, n::Int)
    print_environment(io)
    print_fact(io, "bed", bed)
    print_fact(io, "m, n", "m = $(m), n = $(n)")
    print_fact(io, "k", K)
    return nothing
end

"""
    warm_up(::Type{T}, ::Type{S}, W)

Run both products once on a `SnpLinAlg{T}` of `W` with `K` right-hand sides
of element type `S`, through `timed_run` as the timed run calls them, so the
timed run on the file does not compile them.
"""
function warm_up(::Type{T}, ::Type{S}, W::SnpArray) where {T, S}
    m, n = size(W)
    operator = SnpLinAlg{T}(W; center = true, scale = true, impute = true)
    timed_run(mul!, Matrix{S}(undef, m, K), operator,
              randn(Xoshiro(0), S, n, K))
    timed_run(mul!, Matrix{S}(undef, n, K), transpose(operator),
              randn(Xoshiro(0), S, m, K))
    return nothing
end

"""
    print_row(io, label, product, variant, timing, fmas)

Print one row of the timing table with `label` in the Type column; `timing`
is `(seconds, compile_seconds)` from `timed_run`.
"""
function print_row(
    io::IO,
    label::AbstractString,
    product::AbstractString,
    variant::AbstractString,
    timing::NTuple{2, Float64},
    fmas::Float64,
)
    seconds, compile_seconds = timing
    print_table_row(
        io, TIMING_TABLE, label, product, string(K), variant,
        @sprintf("%.3f", seconds), @sprintf("%.3f", compile_seconds),
        @sprintf("%.2f", fmas / seconds / 1e9),
    )
    return nothing
end

"""
    checksum_row(label, product, out) -> String

Return the checksum table row holding `sum(abs2, out)`.
"""
function checksum_row(
    label::AbstractString,
    product::AbstractString,
    out::Matrix{<:AbstractFloat},
)
    return table_row(CHECKSUM_TABLE, label, "`$(product)`",
                     @sprintf("%.17g", sum(abs2, out)))
end

"""
    run_type(io, ::Type{T}, G) -> Vector{String}

Print the timing rows of both products for element type `T` and return their
checksum rows.
"""
function run_type(io::IO, ::Type{T}, G::SnpArray) where T <: AbstractFloat
    m, n = size(G)
    warm_up(T, T, warmup_genotypes(m))
    operator = SnpLinAlg{T}(G; center = true, scale = true, impute = true)
    X = randn(Xoshiro(1), T, n, K)
    Y = randn(Xoshiro(2), T, m, K)
    AX = Matrix{T}(undef, m, K)
    AtX = Matrix{T}(undef, n, K)
    fmas = Float64(m) * n * K
    label = string(T)
    print_row(io, label, "A*X", matrix_variant(T, m, K),
              timed_run(mul!, AX, operator, X), fmas)
    print_row(io, label, "Aᵀ*X",
              has_fork_internals() ? "mul! (register-tiled)" : "mul!",
              timed_run(mul!, AtX, transpose(operator), Y), fmas)
    return [checksum_row(label, "A*X", AX),
            checksum_row(label, "Aᵀ*X", AtX)]
end

"""
    run_mixed(io, G) -> Vector{String}

Print the timing rows of both products for a `SnpLinAlg{Float32}` with
`Float64` right-hand sides and outputs, and return their checksum rows.
"""
function run_mixed(io::IO, G::SnpArray)
    m, n = size(G)
    warm_up(Float32, Float64, warmup_genotypes(m))
    operator = SnpLinAlg{Float32}(G; center = true, scale = true,
                                  impute = true)
    X = randn(Xoshiro(1), Float64, n, K)
    Y = randn(Xoshiro(2), Float64, m, K)
    AX = Matrix{Float64}(undef, m, K)
    AtX = Matrix{Float64}(undef, n, K)
    fmas = Float64(m) * n * K
    label = "Float32→Float64"
    print_row(io, label, "A*X", matrix_variant(Float32, m, K),
              timed_run(mul!, AX, operator, X), fmas)
    print_row(io, label, "Aᵀ*X", "mul! (register-tiled)",
              timed_run(mul!, AtX, transpose(operator), Y), fmas)
    return [checksum_row(label, "A*X", AX),
            checksum_row(label, "Aᵀ*X", AtX)]
end

function main()
    kind = has_fork_internals() ? "fork" : "upstream"
    path = report_path(
        RESULTS_DIR,
        "matmul_$(Sys.CPU_NAME)_$(kind)_t$(Threads.nthreads())",
    )
    io = open(path, "w")
    emit(io, "# `matmul.jl` on $(Sys.CPU_NAME)")
    emit(io, "")
    emit(io, "## Environment")
    emit(io, "")
    bed = bed_or_default(io, BED)
    G = SnpArray(bed)
    print_header(io, bed, size(G, 1), size(G, 2))
    emit(io, "")
    emit(io, "## Timings")
    emit(io, "")
    m = size(G, 1)
    emit(io, "Single run of each product after a warm-up on a simulated " *
             "`$(m) x $(warmup_columns(m))` matrix; `compile seconds` " *
             "should read about 0.")
    emit(io, "")
    print_table_header(io, TIMING_TABLE)
    checksums = String[]
    for T in (Float32, Float64)
        append!(checksums, run_type(io, T, G))
    end
    # Upstream SnpArrays has no mixed-precision matrix products.
    has_fork_internals() && append!(checksums, run_mixed(io, G))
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
