# Check that two `<prefix>_verify.bin` files from `compare_upstream.jl` agree.
#
#     julia --project=benchmark benchmark/compare_verify.jl a_verify.bin \
#       b_verify.bin [m] [n]
#
# Prints the relative error norm(a - b) / norm(b) and fails when it exceeds
# the tolerance for an `m x n` genotype matrix. The files are not compared
# byte for byte because the two packages round differently. Pass the `m` and
# `n` that `compare_upstream.jl` ran with.
# Defaults: m = 8192, n = 49152; both paths are required.
using LinearAlgebra
using SnpArrays
include(joinpath(@__DIR__, "common.jl"))

"""
    read_float64s(path) -> Vector{Float64}

Read the whole of `path` as native-endian `Float64` values.
"""
function read_float64s(path::AbstractString)
    bytes = filesize(path)
    bytes % sizeof(Float64) == 0 ||
        error("$(path) has $(bytes) bytes, not a whole number of Float64s")
    return read!(path, Vector{Float64}(undef, bytes ÷ sizeof(Float64)))
end

function main()
    first_path = argument(1, "")
    second_path = argument(2, "")
    (isempty(first_path) || isempty(second_path)) && throw(ArgumentError(
        "usage: compare_verify.jl a_verify.bin b_verify.bin [m] [n]",
    ))
    m = parse(Int, argument(3, string(DEFAULT_M)))
    n = parse(Int, argument(4, string(DEFAULT_N)))
    a = read_float64s(first_path)
    b = read_float64s(second_path)
    # A*x, Aᵀ*y, then A*X and Aᵀ*Y with 8 columns each.
    expected = 9 * (m + n)
    length(a) == length(b) == expected || error(
        "$(first_path) holds $(length(a)) values and $(second_path) ",
        "$(length(b)); an $(m) x $(n) run writes $(expected)",
    )
    relative = norm(a .- b) / norm(b)
    tolerance = relative_tolerance(Float64, m, n)
    println("relative error = ", relative, " (tolerance = ", tolerance, ")")
    relative <= tolerance ||
        error("relative error $(relative) exceeds $(tolerance)")
    return nothing
end

main()
