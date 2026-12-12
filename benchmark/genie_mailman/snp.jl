# Time SnpLinAlg Zᵀ*U and Z*W on a GENIE benchmark input and print a CSV row.
#
#     julia -t N --project=.. snp.jl prefix n m k reps
#
# `run.sh` calls this from `benchmark/genie_mailman` after `bench run` has
# written `<prefix>_k<k>_*.f32`. Each product is timed with BenchmarkTools
# (one untimed call, then `reps` samples) and the minimum is printed, with the
# relative errors of SnpLinAlg and GENIE against a Float64 SnpLinAlg product.
# Defaults: none; every argument is required.
using LinearAlgebra
using Printf
using SnpArrays
include(joinpath(@__DIR__, "..", "common.jl"))

"""
    read_float32s(path, rows, columns) -> Matrix{Float32}

Read `path` as a column-major `rows x columns` matrix of `Float32`.
"""
function read_float32s(path::AbstractString, rows::Int, columns::Int)
    return read!(path, Matrix{Float32}(undef, rows, columns))
end

"""
    relative_error(A, reference) -> Float64

Return `norm(A - reference) / norm(reference)` in `Float64`.
"""
function relative_error(A::Matrix{Float32}, reference::Matrix{Float64})
    return norm(Float64.(A) .- reference) / norm(reference)
end

"""
    run_genie_input(prefix, n, m, k, reps)

Time both products on `<prefix>.bed` and print the CSV row `run.sh` expects.
"""
function run_genie_input(prefix::AbstractString, n::Int, m::Int, k::Int,
                         reps::Int)
    tag = "$(prefix)_k$(k)"
    U = Matrix(transpose(read_float32s("$(tag)_U.f32", k, n)))   # n x k
    W = read_float32s("$(tag)_W.f32", m, k)                      # m x k
    ZtU_genie = Matrix(transpose(read_float32s("$(tag)_ZtU_genie.f32", k, m)))
    ZW_genie = read_float32s("$(tag)_ZW_genie.f32", n, k)
    s = SnpArray("$(prefix).bed")
    Z32 = SnpLinAlg{Float32}(s; center = true, scale = true)
    Z64 = SnpLinAlg{Float64}(s; center = true, scale = true)
    ZtU = Matrix{Float32}(undef, m, k)
    ZW = Matrix{Float32}(undef, n, k)
    t_atx = benchmark_call(mul!, ZtU, transpose(Z32), U; samples = reps)[1]
    t_ax = benchmark_call(mul!, ZW, Z32, W; samples = reps)[1]
    ZtU64 = transpose(Z64) * Float64.(U)
    ZW64 = Z64 * Float64.(W)
    @printf(
        "%d,%d,%d,%d,%.6f,%.6f,%.2e,%.2e,%.2e,%.2e\n",
        n, m, k, Threads.nthreads(), t_atx, t_ax,
        relative_error(ZtU, ZtU64), relative_error(ZW, ZW64),
        relative_error(ZtU_genie, ZtU64), relative_error(ZW_genie, ZW64),
    )
    return nothing
end

function main()
    length(ARGS) == 5 ||
        throw(ArgumentError("usage: snp.jl prefix n m k reps"))
    n, m, k, reps = parse.(Int, view(ARGS, 2:5))
    run_genie_input(ARGS[1], n, m, k, reps)
    return nothing
end

main()
