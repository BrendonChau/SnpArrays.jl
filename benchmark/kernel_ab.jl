# Scratch: A X kernels of two source trees in one process, taking turns.
#     julia -t N --project=ENV ab.jl OLD_LINALG_DIR NEW_LINALG_DIR
using Printf, Random, SnpArrays, Statistics

const DIRS = (ARGS[1], ARGS[2])

for (name, index) in ((:Old, 1), (:New, 2))
    @eval module $name
    using SnpArrays.SIMD
    using SnpArrays: LOOKUP_CHUNK_SNPS, LOOKUP_GROUP_BUDGET, LOOKUP_ROW_TILE,
        RegisterTileTask, SIMD_FLOAT, TASKS_PER_THREAD, _add_register_tile!,
        _load_vectors, _lookup_slice_shape, _multiply_add_blocks,
        _pack_rhs_panel!, _resize_workspace!, _task_axis_step, _unsafe_getindex,
        _zero_accumulators
    const DIR = $(DIRS[index])
    include(joinpath(DIR, "schedule_lookup.jl"))
    include(joinpath(DIR, "matmul_lookup.jl"))
    include(joinpath(DIR, "matmul_AX.jl"))
    end
end

lookup!(M, out, A, X, workspace, blk) = M._snparray_AX_lookup_schedule!(
    out, A.s.data, X, A.values, size(A, 1), workspace, blk)

function tiles!(M, out::Matrix{T}, A, X, panel, blk) where {T}
    m, k = size(out)
    _, column_step, _ = SnpArrays._snparray_AX_steps(T, m, k)
    lanes = SnpArrays._rhs_width(T, k)
    resize!(panel, 2lanes * column_step)
    task = SnpArrays.RegisterTileTask(out, A.s.data, A.values, panel, 0, 0)
    return M._snparray_AX_task!(task, X, 1:m, column_step, 1:k,
        Val(SnpArrays._register_tile_shape(T)[1]), Val(lanes))
end

function compare(label, run!, A::SnpLinAlg{T}, k, rounds) where {T}
    m, n = size(A)
    X = randn(T, n, k)
    outs = (zeros(T, m, k), zeros(T, m, k))
    workspace, blk = T[], UInt8[]
    times = (Float64[], Float64[])
    for round in 0:rounds, turn in 1:2
        which = mod1(round + turn, 2)
        fill!(outs[which], 0)
        elapsed = @elapsed run!((Old, New)[which], outs[which], A, X, workspace, blk)
        round > 0 && push!(times[which], 1e3 * elapsed)
    end
    before, after = median.(times)
    @printf("| %d | %s | %s | %d | %.1f | %.1f | %.2fx | %s |\n",
        SnpArrays.VECTOR_BYTES[], label, T, k, before, after, before / after,
        outs[1] == outs[2] ? "same" : "DIFFERENT")
    flush(stdout)
    return nothing
end

function main()
    wide = SnpArray(undef, 50000, 16384)
    short = SnpArray(undef, 2048, 16384)
    rand!(Xoshiro(1), wide.data)
    rand!(Xoshiro(2), short.data)
    println(Sys.CPU_NAME, ", lookup on ", Threads.nthreads(),
        " threads with m = 50000, tiles on 1 with m = 2048, n = 16384\n")
    println("| bytes | kernel | type | k | before ms | after ms | speedup | output |")
    println("|---:|---|---|---:|---:|---:|---:|---|")
    for bytes in (64, 32), T in (Float32, Float64)
        SnpArrays.VECTOR_BYTES[] = bytes
        A = SnpLinAlg{T}(wide; center = true, scale = true)
        for k in (8, 16, 32)
            compare("lookup", lookup!, A, k, 15)
        end
        B = SnpLinAlg{T}(short; center = true, scale = true)
        for k in (2, 3, 8, 32)
            compare("tiles", tiles!, B, k, 15)
        end
    end
    return nothing
end

main()
