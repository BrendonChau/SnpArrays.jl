# Time SnpLinAlg mul! with whichever SnpArrays the active project provides.
#
#     julia -t N --project=benchmark benchmark/compare_upstream.jl \
#       [m] [n] [genotype_prefix] [output_prefix]
#
# Each product is timed with BenchmarkTools (one untimed call, then 5 samples)
# and the minimum is reported. The four Float64 products at k = 8 are written
# to `<output_prefix>_verify.bin`. An empty string selects the default of an
# argument.
# Defaults: m = 8192, n = 49152, genotype_prefix = `default_prefix(m, n)` in
# `common.jl` (under `tempdir()`), output_prefix = "compare".
#
# To compare this fork with the registered package, set up a scratch
# environment once:
#
#     julia --project=/path/to/scratch \
#       -e 'using Pkg; Pkg.add(["SnpArrays", "BenchmarkTools"])'
#
# Run the fork first; it simulates `<genotype_prefix>.bed` if absent. Then run
# the registered package on the same genotype prefix with a different output
# prefix, so both read the same genotypes:
#
#     julia -t 12 --project=benchmark benchmark/compare_upstream.jl \
#       8192 49152 /tmp/genotypes /tmp/fork
#     julia -t 12 --project=/path/to/scratch benchmark/compare_upstream.jl \
#       8192 49152 /tmp/genotypes /tmp/upstream
#
# Check that the two packages agree before comparing timings:
#
#     julia --project=benchmark benchmark/compare_verify.jl \
#       /tmp/fork_verify.bin /tmp/upstream_verify.bin 8192 49152
using LinearAlgebra
using Printf
using Random
using SnpArrays
include(joinpath(@__DIR__, "common.jl"))

const M = parse(Int, argument(1, string(DEFAULT_M)))
const N = parse(Int, argument(2, string(DEFAULT_N)))
const GENOTYPE_PREFIX = argument(3, default_prefix(M, N))
const OUTPUT_PREFIX = argument(4, "compare")

"""
    TIMING_TABLE

Columns of the timing table.
"""
const TIMING_TABLE = Table(
    ["Type", "Product", "k", "min ms", "GFMA/s"], [7, 7, 4, 10, 8],
    [false, false, true, true, true],
)

"""
    report(::Type{T}, product, k, seconds, flops)

Print one row of the timing table in milliseconds and GFMA/s.
"""
function report(
    ::Type{T},
    product::AbstractString,
    k::Int,
    seconds::Float64,
    flops::Float64,
) where T
    print_table_row(stdout, TIMING_TABLE, string(T), product, string(k),
                    @sprintf("%.3f", seconds * 1000),
                    @sprintf("%.2f", flops / seconds / 1e9))
    return nothing
end

"""
    write_verification(path, G)

Write the four `Float64` products at `k = 8` on `G`, so two packages can be
checked for agreement across processes.
"""
function write_verification(path::AbstractString, G::SnpArray)
    m, n = size(G)
    k = 8
    operator = SnpLinAlg{Float64}(G; center = true, scale = true,
                                  impute = true)
    x = randn(Xoshiro(11), Float64, n)
    y = randn(Xoshiro(12), Float64, m)
    X = randn(Xoshiro(13), Float64, n, k)
    Y = randn(Xoshiro(14), Float64, m, k)
    io = open(path, "w")
    write(io, mul!(Vector{Float64}(undef, m), operator, x))
    write(io, mul!(Vector{Float64}(undef, n), transpose(operator), y))
    write(io, mul!(Matrix{Float64}(undef, m, k), operator, X))
    write(io, mul!(Matrix{Float64}(undef, n, k), transpose(operator), Y))
    close(io)
    return nothing
end

"""
    run_benchmarks(G)

Print the timing line of every product for both element types.
"""
function run_benchmarks(G::SnpArray)
    rows, n = size(G)
    print_table_header(stdout, TIMING_TABLE)
    for T in (Float32, Float64)
        operator = SnpLinAlg{T}(G; center = true, scale = true,
                                impute = true)

        x = randn(Xoshiro(1), T, n)
        out = Vector{T}(undef, rows)
        seconds = benchmark_call(mul!, out, operator, x)[1]
        report(T, "A*x", 1, seconds, Float64(rows) * n)

        y = randn(Xoshiro(2), T, rows)
        out_t = Vector{T}(undef, n)
        seconds = benchmark_call(mul!, out_t, transpose(operator), y)[1]
        report(T, "Aᵀ*y", 1, seconds, Float64(rows) * n)

        for k in (8, 32, 128)
            X = randn(Xoshiro(3), T, n, k)
            out_matrix = Matrix{T}(undef, rows, k)
            seconds = benchmark_call(mul!, out_matrix, operator, X)[1]
            report(T, "A*X", k, seconds, Float64(rows) * n * k)
        end

        for k in (8, 32, 128)
            Y = randn(Xoshiro(4), T, rows, k)
            out_tmatrix = Matrix{T}(undef, n, k)
            seconds = benchmark_call(mul!, out_tmatrix, transpose(operator),
                                     Y)[1]
            report(T, "Aᵀ*Y", k, seconds, Float64(rows) * n * k)
        end
    end
    return nothing
end

function main()
    G = load_genotypes(stdout, M, N, GENOTYPE_PREFIX)
    print_environment(stdout)
    print_fact(stdout, "bed", GENOTYPE_PREFIX * ".bed")
    print_fact(stdout, "m, n", "m = $(M), n = $(N)")

    write_verification(OUTPUT_PREFIX * "_verify.bin", G)

    println()
    run_benchmarks(G)
    return nothing
end

main()
