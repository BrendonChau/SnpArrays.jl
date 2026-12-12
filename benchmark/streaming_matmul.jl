# Time the streamed SnpLinAlgStream products A*X, Aᵀ*X, and A*(Aᵀ*X)/n with
# k right-hand sides on a PLINK bed file.
#
#     julia -t N --project=benchmark benchmark/streaming_matmul.jl \
#       [bed] [k] [width] [results_dir]
#
# Each product is one sweep over the file, run once after a warm-up run of
# the same products on simulated genotypes with the same m and at least 64
# SNPs (`warmup_genotypes` in `common.jl`); the compile seconds that
# `@timed` measures during the timed run are listed as a check and should
# read about 0. The last row is the mixed-precision product: a
# Float32 stream with Float64 right-hand sides and output. The right-hand
# sides match `matmul.jl`, so the A*X and Aᵀ*X checksums are comparable with
# its report.
# The report is also written to a timestamped markdown file in `results_dir`.
# An empty string selects the default of an argument.
# Defaults: bed = the 8192 x 49152 genotypes `load_genotypes` in `common.jl`
# simulates under `tempdir()` (reused once written), k = 128, width = 4096
# SNPs per chunk, results_dir = `results/` next to this script.
using LinearAlgebra
using Printf
using Random
using SnpArrays
include(joinpath(@__DIR__, "common.jl"))

const BED = argument(1, "")
const K = parse(Int, argument(2, "128"))
const WIDTH = parse(Int, argument(3, "4096"))
const RESULTS_DIR = argument(4, joinpath(@__DIR__, "results"))

"""
    TIMING_TABLE

Columns of the timing table.
"""
const TIMING_TABLE = Table(
    ["Type", "Product", "k", "seconds", "compile seconds", "GFMA/s"],
    [25, 10, 4, 9, 15, 8],
    [false, false, true, true, true, true],
)

"""
    CHECKSUM_TABLE

Columns of the checksum table.
"""
const CHECKSUM_TABLE = Table(
    ["Type", "Product", "sum(abs2)"], [25, 12, 24], [false, false, true],
)

"""
    print_header(io, bed, stream)

Print the environment facts as a markdown table.
"""
function print_header(io::IO, bed::AbstractString, stream::SnpLinAlgStream)
    m, n = size(stream)
    print_environment(io)
    print_fact(io, "bed", bed)
    print_fact(io, "bed bytes", filesize(bed))
    print_fact(io, "m, n", "m = $(m), n = $(n)")
    print_fact(io, "k", K)
    print_fact(io, "width", stream.width)
    print_fact(io, "chunks", length(stream))
    print_fact(io, "prefetch", stream.prefetch)
    print_fact(io, "readers", stream.readers)
    return nothing
end

"""
    print_row(io, type, product, timing, fmas)

Print one row of the timing table; `timing` is `(seconds, compile_seconds)`
from `timed_run`.
"""
function print_row(
    io::IO,
    type::AbstractString,
    product::AbstractString,
    timing::NTuple{2, Float64},
    fmas::Float64,
)
    seconds, compile_seconds = timing
    print_table_row(
        io, TIMING_TABLE, type, product, string(K), @sprintf("%.3e", seconds),
        @sprintf("%.3e", compile_seconds),
        @sprintf("%.2f", fmas / seconds / 1e9),
    )
    return nothing
end

"""
    checksum_row(type, product, out) -> String

Return the checksum table row holding `sum(abs2, out)`.
"""
function checksum_row(
    type::AbstractString,
    product::AbstractString,
    out::Matrix{<:AbstractFloat},
)
    return table_row(CHECKSUM_TABLE, type, "`$(product)`",
                     @sprintf("%.17g", sum(abs2, out)))
end

"""
    warm_up_type(stream::SnpLinAlgStream{T})

Run the three streamed products once on `stream` with `K` right-hand sides,
through `timed_run` as the timed run calls them.
"""
function warm_up_type(stream::SnpLinAlgStream{T}) where T <: AbstractFloat
    m, n = size(stream)
    X = randn(Xoshiro(0), T, n, K)
    Y = randn(Xoshiro(0), T, m, K)
    timed_run(streamed_mul!, Matrix{T}(undef, m, K), stream, X)
    timed_run(streamed_mul!, Matrix{T}(undef, n, K), stream, Y;
              transpose = true)
    timed_run(streamed_grm_mul!, Matrix{T}(undef, m, K), stream, Y)
    return nothing
end

"""
    warm_up_mixed(stream::SnpLinAlgStream{Float32})

Run the mixed-precision A*(Aᵀ*X)/n once on `stream` with `K` right-hand
sides, through `timed_run` as the timed run calls it.
"""
function warm_up_mixed(stream::SnpLinAlgStream{Float32})
    m = size(stream, 1)
    Y = randn(Xoshiro(0), Float64, m, K)
    timed_run(streamed_grm_mul!, Matrix{Float64}(undef, m, K), stream, Y)
    return nothing
end

"""
    run_type(io, stream::SnpLinAlgStream{T}) -> Vector{String}

Print the timing rows of the three streamed products and return their
checksum rows.
"""
function run_type(io::IO, stream::SnpLinAlgStream{T}) where T <: AbstractFloat
    m, n = size(stream)
    X = randn(Xoshiro(1), T, n, K)
    Y = randn(Xoshiro(2), T, m, K)
    AX = Matrix{T}(undef, m, K)
    AtX = Matrix{T}(undef, n, K)
    V = Matrix{T}(undef, m, K)
    fmas = Float64(m) * n * K
    type = string(T)
    print_row(io, type, "A*X", timed_run(streamed_mul!, AX, stream, X), fmas)
    print_row(io, type, "Aᵀ*X",
              timed_run(streamed_mul!, AtX, stream, Y; transpose = true), fmas)
    print_row(io, type, "A*(Aᵀ*X)/n",
              timed_run(streamed_grm_mul!, V, stream, Y), 2 * fmas)
    return [checksum_row(type, "A*X", AX), checksum_row(type, "Aᵀ*X", AtX),
            checksum_row(type, "A*(Aᵀ*X)/n", V)]
end

"""
    run_mixed(io, stream::SnpLinAlgStream{Float32}) -> Vector{String}

Print the timing row of the mixed-precision A*(Aᵀ*X)/n, with `Float64`
right-hand sides and output, and return its checksum row.
"""
function run_mixed(io::IO, stream::SnpLinAlgStream{Float32})
    m, n = size(stream)
    Y = randn(Xoshiro(2), Float64, m, K)
    V = Matrix{Float64}(undef, m, K)
    type = "Float32 stream, Float64 X"
    print_row(io, type, "A*(Aᵀ*X)/n",
              timed_run(streamed_grm_mul!, V, stream, Y),
              2 * Float64(m) * n * K)
    return [checksum_row(type, "A*(Aᵀ*X)/n", V)]
end

"""
    make_stream(::Type{T}, path) -> SnpLinAlgStream{T}

Open `path` as a centered, scaled, imputed stream of `WIDTH`-SNP chunks.
"""
function make_stream(::Type{T}, path::AbstractString) where T <: AbstractFloat
    return SnpLinAlgStream{T}(path; width = WIDTH, center = true,
                              scale = true, impute = true)
end

function main()
    path = report_path(
        RESULTS_DIR,
        "streaming_matmul_$(Sys.CPU_NAME)_t$(Threads.nthreads())",
    )
    io = open(path, "w")
    emit(io, "# `streaming_matmul.jl` on $(Sys.CPU_NAME)")
    emit(io, "")
    emit(io, "## Environment")
    emit(io, "")
    bed = bed_or_default(io, BED)
    stream = make_stream(Float32, bed)
    print_header(io, bed, stream)
    warmup_path = joinpath(mktempdir(), "warmup.bed")
    write_bed(warmup_path, warmup_genotypes(size(stream, 1)))
    emit(io, "")
    emit(io, "## Timings")
    emit(io, "")
    m = size(stream, 1)
    emit(io, "Single run of each product after a warm-up on a simulated " *
             "`$(m) x $(warmup_columns(m))` file; `compile seconds` " *
             "should read about 0.")
    emit(io, "")
    print_table_header(io, TIMING_TABLE)
    checksums = String[]
    for T in (Float32, Float64)
        warm_up_type(make_stream(T, warmup_path))
        append!(checksums, run_type(io, make_stream(T, bed)))
    end
    warm_up_mixed(make_stream(Float32, warmup_path))
    append!(checksums, run_mixed(io, make_stream(Float32, bed)))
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
