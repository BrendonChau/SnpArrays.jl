# julia -t T --project=SnpArrays.jl snp.jl <prefix> <n> <m> <k> <reps>
using SnpArrays, LinearAlgebra, Printf
prefix, n, m, k, reps = ARGS[1], parse.(Int, ARGS[2:5])...
tag = "$(prefix)_k$(k)"
readf32(f, dims...) = reshape(reinterpret(Float32, read(f)), dims...)
U = Matrix{Float32}(transpose(readf32("$(tag)_U.f32", k, n)))        # n x k
W = Matrix{Float32}(readf32("$(tag)_W.f32", m, k))                   # m x k
ZtU_g = Matrix{Float32}(transpose(readf32("$(tag)_ZtU_genie.f32", k, m)))
ZW_g  = Matrix{Float32}(readf32("$(tag)_ZW_genie.f32", n, k))
s = SnpArray("$(prefix).bed")
Z32 = SnpLinAlg{Float32}(s; center = true, scale = true)
Z64 = SnpLinAlg{Float64}(s; center = true, scale = true)
function best(f, reps)
    f(); t = Inf
    for _ in 1:reps; t = min(t, @elapsed f()); end
    return t
end
ZtU = Matrix{Float32}(undef, m, k); ZW = Matrix{Float32}(undef, n, k)
t_atx = best(() -> mul!(ZtU, transpose(Z32), U), reps)
t_ax  = best(() -> mul!(ZW, Z32, W), reps)
ZtU64 = transpose(Z64) * Float64.(U); ZW64 = Z64 * Float64.(W)
relerr(A, R) = norm(Float64.(A) .- R) / norm(R)
@printf("%d,%d,%d,%d,%.6f,%.6f,%.2e,%.2e,%.2e,%.2e\n", n, m, k, Threads.nthreads(),
        t_atx, t_ax, relerr(ZtU, ZtU64), relerr(ZW, ZW64), relerr(ZtU_g, ZtU64), relerr(ZW_g, ZW64))
