# Time the streamed product A*(Aᵀ*Q)/n against the in-memory SnpLinAlg pair.
#
#     julia -t N --project=benchmark benchmark/streaming.jl [m] [n] [prefix]
#
# The genotypes are the `m x n` matrix that `load_genotypes` in `common.jl`
# simulates into `<prefix>.bed` (reused once written). Each product is timed
# with BenchmarkTools (one untimed call, then 3 samples) and the minimum is
# printed. An empty string selects the default of an argument.
# Defaults: m = 8192, n = 49152, prefix = `default_prefix(m, n)` in
# `common.jl` (under `tempdir()`).
using LinearAlgebra
using Printf
using Random
using SnpArrays
include(joinpath(@__DIR__, "common.jl"))

const M = parse(Int, argument(1, string(DEFAULT_M)))
const N = parse(Int, argument(2, string(DEFAULT_N)))
const PREFIX = argument(3, default_prefix(M, N))

"""
    TIMING_TABLE

Columns of the timing table, in seconds.
"""
const TIMING_TABLE = Table(
    ["T", "k", "mem AᵀQ", "mem A*U", "mem total", "stream(pf)",
     "stream(no pf)", "stream(mixed)"],
    [7, 4, 8, 8, 9, 10, 13, 13],
    [false, true, true, true, true, true, true, true],
)

"""
    print_header(m, n, path)

Print the environment facts and the size of the streamed file.
"""
function print_header(m::Int, n::Int, path::AbstractString)
    print_environment(stdout)
    print_fact(stdout, "bed", path)
    print_fact(stdout, "bed bytes", filesize(path))
    print_fact(stdout, "m, n", "m = $(m), n = $(n)")
    return nothing
end

"""
    report_page_cache(path)

Print the size of `path` and the page-cache size from `/proc/meminfo`, or
nothing where that file does not exist.
"""
function report_page_cache(path::AbstractString)
    isfile("/proc/meminfo") || return nothing
    cached_kb = 0
    for line in eachline("/proc/meminfo")
        if startswith(line, "Cached:")
            cached_kb = parse(Int, split(line)[2])
        end
    end
    println("file size = ", filesize(path), " bytes; /proc/meminfo Cached = ",
            cached_kb, " kB (warm-up reads populate the page cache; ",
            "timed calls below are expected to hit it)")
    return nothing
end

"""
    inmemory_pair!(V, U, sla, Q) -> V

Compute `U = Aᵀ*Q`, then `V = A*U`, with the in-memory `sla`.
"""
function inmemory_pair!(V::Matrix{T}, U::Matrix{T}, sla::SnpLinAlg{T},
                        Q::Matrix{T}) where T
    mul!(U, transpose(sla), Q)
    mul!(V, sla, U)
    return V
end

"""
    run_benchmarks(G, path)

Print the correctness checks of the streamed products on `G`, read from
`path`, then their timing table.
"""
function run_benchmarks(G::SnpArray, path::AbstractString)
    m, n = size(G)
    println()
    rows = String[]
    for T in (Float32, Float64)
        sla = SnpLinAlg{T}(G; center = true, scale = true,
                           impute = true)
        for k in (8, 64)
            Q = randn(Xoshiro(1), T, m, k)
            U = Matrix{T}(undef, n, k)
            V = Matrix{T}(undef, m, k)

            t_atq = benchmark_call(mul!, U, transpose(sla), Q;
                                   samples = 3)[1]
            t_au = benchmark_call(mul!, V, sla, U; samples = 3)[1]

            t_total = benchmark_call(inmemory_pair!, V, U, sla, Q;
                                     samples = 3)[1]

            stream = SnpLinAlgStream{T}(path; m = m, width = 4096,
                                        center = true, scale = true,
                                        impute = true)
            V2 = Matrix{T}(undef, m, k)
            t_stream = benchmark_call(streamed_grm_mul!, V2, stream, Q;
                                      samples = 3)[1]

            err = norm(V2 .- V ./ n) / norm(V ./ n)
            tol = relative_tolerance(T, m, n)
            println("correctness check T=", T, " k=", k, ": rel err = ", err,
                    " (tol = ", tol, ")")
            err < tol || error("streamed_grm_mul! correctness check failed: " *
                               "rel err $err >= tol $tol for T=$T, k=$k")

            stream_noprefetch = SnpLinAlgStream{T}(
                path; m = m, width = 4096, prefetch = false, center = true,
                scale = true, impute = true,
            )
            V3 = Matrix{T}(undef, m, k)
            t_stream_noprefetch = benchmark_call(
                streamed_grm_mul!, V3, stream_noprefetch, Q; samples = 3,
            )[1]

            mixed_str = "-"
            if T == Float32
                Q64 = Matrix{Float64}(Q)
                V64 = Matrix{Float64}(undef, m, k)
                t_mixed = benchmark_call(streamed_grm_mul!, V64, stream, Q64;
                                         samples = 3)[1]
                err_mixed = norm(V64 .- Matrix{Float64}(V) ./ n) /
                            norm(Matrix{Float64}(V) ./ n)
                tol32 = relative_tolerance(Float32, m, n)
                println("correctness check T=", T, " k=", k,
                        " (mixed): rel err = ", err_mixed, " (tol = ", tol32,
                        ")")
                err_mixed < tol32 || error("streamed_grm_mul! mixed-" *
                                           "precision correctness check " *
                                           "failed: rel err $err_mixed >= " *
                                           "tol $tol32 for k=$k")
                mixed_str = @sprintf("%.3f", t_mixed)
            end
            push!(rows, table_row(
                TIMING_TABLE, string(T), string(k), @sprintf("%.3f", t_atq),
                @sprintf("%.3f", t_au), @sprintf("%.3f", t_total),
                @sprintf("%.3f", t_stream),
                @sprintf("%.3f", t_stream_noprefetch), mixed_str,
            ))
        end
    end
    println()
    print_table_header(stdout, TIMING_TABLE)
    for row in rows
        emit(stdout, row)
    end
    return nothing
end

function main()
    G = load_genotypes(stdout, M, N, PREFIX)
    path = PREFIX * ".bed"
    print_header(M, N, path)
    report_page_cache(path)
    run_benchmarks(G, path)
    return nothing
end

main()
