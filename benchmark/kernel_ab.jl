# Scratch: one thread of transpose(A) X from two source trees, taking turns.
#     julia --project=ENV atx_ab.jl OLD_LINALG_DIR NEW_LINALG_DIR
using Printf, Random, SnpArrays, Statistics

const DIRS = (ARGS[1], ARGS[2])

for (name, index) in ((:Old, 1), (:New, 2))
    @eval module $name
    using SnpArrays.SIMD
    using SnpArrays: RegisterTileTask, SIMD_FLOAT, _add_register_tile!,
        _load_vectors, _multiply_add_blocks, _pack_rhs_panel!, _unsafe_getindex,
        _zero_accumulators
    include(joinpath($(DIRS[index]), "matmul_AtX.jl"))
    end
end

function run!(M, out::Matrix{T}, A, X, panel) where {T}
    n, k = size(out)
    row_step, _, _ = SnpArrays._snparray_AtX_steps(T, n, k)
    lanes = SnpArrays._rhs_width(T, k)
    resize!(panel, 2lanes * row_step)
    task = SnpArrays.RegisterTileTask(out, A.s.data, A.values, panel, 0, 0)
    tile = SnpArrays._detect_atx_tile_columns(SnpArrays.VECTOR_BYTES[])
    return M._snparray_AtX_task!(task, X, row_step, size(A, 1), 1:n, 1:k,
        Val(tile), Val(lanes))
end

function compare(A::SnpLinAlg{T}, k, rounds) where {T}
    m, n = size(A)
    X = randn(T, m, k)
    outs = (zeros(T, n, k), zeros(T, n, k))
    panel = T[]
    times = (Float64[], Float64[])
    for round in 0:rounds, turn in 1:2
        which = mod1(round + turn, 2)
        fill!(outs[which], 0)
        elapsed = @elapsed run!((Old, New)[which], outs[which], A, X, panel)
        round > 0 && push!(times[which], 1e3 * elapsed)
    end
    before, after = median.(times)
    @printf("| %d | %s | %d | %.1f | %.1f | %.2fx | %s |\n",
        SnpArrays.VECTOR_BYTES[], T, k, before, after, before / after,
        outs[1] == outs[2] ? "same" : "DIFFERENT")
    flush(stdout)
    return nothing
end

function main()
    G = SnpArray(undef, 50000, 2048)
    rand!(Xoshiro(1), G.data)
    println(Sys.CPU_NAME, ", 1 thread, m = 50000, n = 2048\n")
    println("| bytes | type | k | before ms | after ms | speedup | output |")
    println("|---:|---|---:|---:|---:|---:|---|")
    widths = Sys.ARCH === :x86_64 ? (64, 32) : (32,)
    for bytes in widths, T in (Float32, Float64)
        SnpArrays.VECTOR_BYTES[] = bytes
        A = SnpLinAlg{T}(G; center = true, scale = true)
        for k in (2, 8, 32)
            compare(A, k, 15)
        end
    end
    return nothing
end

main()
