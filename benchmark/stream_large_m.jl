# Time the streamed AᵀY and A*U products against the mapped SnpLinAlg on a
# large-m .bed file, with per-chunk stage timings and memory figures.
#
#     julia -t N --project=benchmark benchmark/stream_large_m.jl \
#       bed_path [k] [width] [passes] [T]
#
# Each round runs each product once on the file, after one untimed run of
# the same calls on simulated genotypes with the same m and at least 64
# SNPs (`warmup_genotypes` in `common.jl`); the compile seconds that
# `@timed` measures are printed as a check and should read about 0. The
# chunk stages are
# timed with BenchmarkTools (one untimed call, then 5 samples). Memory figures
# come from the Slurm job's cgroup and from `fincore`, and print as `n/a`
# outside a Slurm job or without `fincore`. An empty string selects the
# default of an argument.
# Defaults: k = 8, width = 4096 SNPs per chunk, passes = 2, T = Float32.
using LinearAlgebra
using Printf
using Random
using SnpArrays
using Statistics: median
include(joinpath(@__DIR__, "common.jl"))

"""
    ROUND_TABLE

Columns of the per-round AᵀY table, in seconds and ratios.
"""
const ROUND_TABLE = Table(
    ["round", "mapped scan", "mapped mul!", "streamed r1", "streamed rd",
     "ratio P1", "ratio P3"],
    [5, 11, 11, 11, 11, 8, 8],
    [true, true, true, true, true, true, true],
)

"""
    FORWARD_TABLE

Columns of the per-round A*U table, in seconds and ratios.
"""
const FORWARD_TABLE = Table(
    ["round", "mapped A*U", "streamed r1", "streamed rd", "rd/mapped",
     "rd/r1"],
    [5, 11, 11, 11, 9, 8],
    [true, true, true, true, true, true],
)

"""
    STAGE_TABLE

Columns of the chunk-stage table, in seconds.
"""
const STAGE_TABLE = Table(
    ["stage", "min s", "median s", "max s"], [21, 8, 8, 8],
    [false, true, true, true],
)

# Path, sample count, and SNP count of the benchmarked `.bed` file, passed
# through the timing helpers instead of closing over globals.
struct BenchTarget
    path::String
    m::Int
    n::Int
end

"""
    cgroup_dir() -> String

Return this job's cgroup v2 directory under the Slurm step's scope, or `""`
outside a Slurm job.
"""
function cgroup_dir()
    job = get(ENV, "SLURM_JOB_ID", "")
    isempty(job) && return ""
    return "/sys/fs/cgroup/system.slice/slurmstepd.scope/job_" * job
end

"""
    cgroup_bytes() -> (current, peak)

Read `memory.current` and `memory.peak` from this job's cgroup directory,
returning `(-1, -1)` when the cgroup files are not present.
"""
function cgroup_bytes()
    dir = cgroup_dir()
    isempty(dir) && return (-1, -1)
    current_path = joinpath(dir, "memory.current")
    peak_path = joinpath(dir, "memory.peak")
    (isfile(current_path) && isfile(peak_path)) || return (-1, -1)
    current = parse(Int, strip(read(current_path, String)))
    peak = parse(Int, strip(read(peak_path, String)))
    return (current, peak)
end

"""
    fincore_bytes(path) -> Int

Return the resident page-cache bytes of `path`, from the `fincore` tool,
returning `-1` when `fincore` is not on the `PATH`.
"""
function fincore_bytes(path::AbstractString)
    Sys.which("fincore") === nothing && return -1
    output = read(`fincore --bytes --output RES --noheadings $path`, String)
    return parse(Int, strip(output))
end

"""
    gib(bytes) -> String

Format `bytes` in GiB, or `n/a` for the `-1` of an unavailable figure.
"""
function gib(bytes::Integer)
    bytes < 0 && return "n/a"
    return @sprintf("%.2f", bytes / 1024.0^3)
end

"""
    timed(label, target, f, args...) -> Float64

Run `f(args...)` once, print one line with its time less compile time, the
compile time, and the memory figures before and after, and return the time.
"""
function timed(label::AbstractString, target::BenchTarget, f::F,
               args...) where F
    (cur0, peak0) = cgroup_bytes()
    fc0 = fincore_bytes(target.path)
    seconds, compile_seconds = timed_run(f, args...)
    (cur1, peak1) = cgroup_bytes()
    fc1 = fincore_bytes(target.path)
    @printf("%-28s %10.3f s (compile %.3f s) | ", label, seconds,
            compile_seconds)
    @printf("mem.current %6s -> %6s GiB | mem.peak %6s GiB | ", gib(cur0),
            gib(cur1), gib(peak1))
    @printf("fincore %6s -> %6s GiB\n", gib(fc0), gib(fc1))
    return seconds
end

"""
    print_header(target, k, width, passes, ::Type{T})

Print the run configuration: thread and CPU identity, problem sizes, the
target file size, the Slurm job id, and the initial cgroup/fincore figures.
"""
function print_header(target::BenchTarget, k::Int, width::Int, passes::Int,
                      ::Type{T}) where T
    print_environment(stdout)
    println()
    println("default readers = ", SnpArrays._default_reader_count())
    println("m = ", target.m)
    println("n = ", target.n)
    println("k = ", k)
    println("width = ", width)
    println("passes = ", passes)
    println("T = ", T)
    println("file size = ", filesize(target.path), " bytes")
    slurm_job_id = get(ENV, "SLURM_JOB_ID", "")
    println("SLURM_JOB_ID = ", slurm_job_id)
    dir = cgroup_dir()
    memory_max_path = joinpath(dir, "memory.max")
    memory_max = !isempty(dir) && isfile(memory_max_path) ?
                 strip(read(memory_max_path, String)) : "n/a"
    println("cgroup memory.max = ", memory_max)
    (cur0, peak0) = cgroup_bytes()
    fc0 = fincore_bytes(target.path)
    println("initial mem.current ", gib(cur0), " GiB, mem.peak ", gib(peak0),
            " GiB, fincore ", gib(fc0), " GiB")
    return nothing
end

"""
    sweep!(U, stream, Y)

Fill `U` with `transpose(A) * Y` for the streamed genotype matrix `A`,
one chunk at a time, through a per-width scratch buffer.
"""
function sweep!(U::Matrix{T}, stream::SnpLinAlgStream{T},
                Y::Matrix{T}) where T
    k = size(Y, 2)
    buffers = Dict{Int, Matrix{T}}()
    for (cols, chunk) in stream
        width = length(cols)
        haskey(buffers, width) || (buffers[width] = Matrix{T}(undef, width, k))
        piece = buffers[width]
        mul!(piece, transpose(chunk), Y)
        copyto!(view(U, cols, :), piece)
    end
    return U
end

"""
    scan!(sla_ref, target, ::Type{T})

Build the mapped `SnpLinAlg{T}` for `target`, computing its column
statistics in the constructor (the "mapped scan"), and store it in
`sla_ref` for the caller to retrieve outside the timed call.
"""
function scan!(sla_ref::Ref{Any}, target::BenchTarget, ::Type{T}) where T
    s = SnpArray(target.path)
    sla_ref[] = SnpLinAlg{T}(s; center=true, scale=true, impute=true)
    return sla_ref
end

"""
    warm_up_rounds(target, k, width, ::Type{T})

Run the calls of one round of `run_rounds` once on `target`, through
`timed_run` as `timed` calls them, and print nothing.
"""
function warm_up_rounds(target::BenchTarget, k::Int, width::Int,
                        ::Type{T}) where T
    Y = randn(Xoshiro(0), T, target.m, k)
    U = Matrix{T}(undef, target.n, k)
    sla_ref = Ref{Any}()
    timed_run(scan!, sla_ref, target, T)
    timed_run(mul!, U, transpose(sla_ref[]::SnpLinAlg{T}), Y)
    for readers in (1, SnpArrays._default_reader_count())
        stream = SnpLinAlgStream{T}(target.path; m=target.m, width=width,
                                    readers=readers, center=true, scale=true,
                                    impute=true)
        timed_run(sweep!, U, stream, Y)
    end
    return nothing
end

"""
    run_rounds(target, k, width, passes, ::Type{T})
        -> (t_scan, t_map, t_s1, t_sd)

Run `passes` rounds of the mapped scan and mul!, and the readers=1 and
readers=default streamed sweeps, checking each streamed result against the
mapped result. Return the per-round elapsed times.
"""
function run_rounds(target::BenchTarget, k::Int, width::Int, passes::Int,
                    ::Type{T}) where T
    m = target.m
    n = target.n
    Y = randn(Xoshiro(1), T, m, k)
    U_map = Matrix{T}(undef, n, k)
    U_s1 = Matrix{T}(undef, n, k)
    U_sd = Matrix{T}(undef, n, k)
    stream1 = SnpLinAlgStream{T}(target.path; m=m, width=width, readers=1,
                                 center=true, scale=true, impute=true)
    default_readers = SnpArrays._default_reader_count()
    stream_default = SnpLinAlgStream{T}(target.path; m=m, width=width,
                                        readers=default_readers, center=true,
                                        scale=true, impute=true)
    t_scan = Vector{Float64}(undef, passes)
    t_map = Vector{Float64}(undef, passes)
    t_s1 = Vector{Float64}(undef, passes)
    t_sd = Vector{Float64}(undef, passes)
    sla_ref = Ref{Any}()
    tol = relative_tolerance(T, m, n)
    for round in 1:passes
        t_scan[round] = timed("mapped scan (round $round)", target, scan!,
                              sla_ref, target, T)
        sla = sla_ref[]::SnpLinAlg{T}
        t_map[round] = timed("mapped mul! (round $round)", target, mul!,
                             U_map, transpose(sla), Y)
        t_s1[round] = timed("streamed readers=1 (round $round)", target,
                            sweep!, U_s1, stream1, Y)
        err1 = norm(U_s1 - U_map) / norm(U_map)
        println("correctness readers=1 (round $round): rel err = ", err1,
                " (tol = ", tol, ")")
        err1 < tol || error("streamed readers=1 correctness check failed: " *
                            "rel err $err1 >= tol $tol (round $round)")

        t_sd[round] = timed(
            "streamed readers=$default_readers (round $round)", target,
            sweep!, U_sd, stream_default, Y,
        )
        errd = norm(U_sd - U_map) / norm(U_map)
        println("correctness readers=$default_readers (round $round): " *
                "rel err = ", errd, " (tol = ", tol, ")")
        errd < tol || error(
            "streamed readers=$default_readers correctness check failed: " *
            "rel err $errd >= tol $tol (round $round)",
        )

        ratio_map = t_sd[round] / t_map[round]
        ratio_s1 = t_sd[round] / t_s1[round]
        @printf("ratio streamed(default)/mapped mul! = %.3f\n", ratio_map)
        @printf("ratio streamed(default)/streamed(readers=1) = %.3f\n",
                ratio_s1)
    end
    sla_ref[] = nothing
    return (t_scan, t_map, t_s1, t_sd)
end

"""
    print_summary(t_map, t_s1, t_sd, passes)

Print the per-round timing table and the P1/P3 median ratios.
"""
function print_summary(t_map::Vector{Float64}, t_s1::Vector{Float64},
                       t_sd::Vector{Float64}, t_scan::Vector{Float64},
                       passes::Int)
    println()
    print_table_header(stdout, ROUND_TABLE)
    ratios_p1 = Vector{Float64}(undef, passes)
    ratios_p3 = Vector{Float64}(undef, passes)
    for round in 1:passes
        ratios_p1[round] = t_sd[round] / t_map[round]
        ratios_p3[round] = t_sd[round] / t_s1[round]
        print_table_row(
            stdout, ROUND_TABLE, string(round),
            @sprintf("%.3f", t_scan[round]), @sprintf("%.3f", t_map[round]),
            @sprintf("%.3f", t_s1[round]), @sprintf("%.3f", t_sd[round]),
            @sprintf("%.3f", ratios_p1[round]),
            @sprintf("%.3f", ratios_p3[round]),
        )
    end
    println()
    @printf("P1 median ratio streamed(default)/mapped = %.3f\n",
            median(ratios_p1))
    @printf("P3 median ratio default/readers=1 = %.3f\n", median(ratios_p3))
    return nothing
end

"""
    forward_sweep!(V, stream, U)

Fill `V` with `A * U` for the streamed genotype matrix `A`, accumulating
each chunk's product with the matching rows of `U` copied into a per-width
scratch buffer.
"""
function forward_sweep!(V::Matrix{T}, stream::SnpLinAlgStream{T},
                        U::Matrix{T}) where T
    k = size(U, 2)
    buffers = Dict{Int, Matrix{T}}()
    fill!(V, zero(T))
    for (cols, chunk) in stream
        width = length(cols)
        haskey(buffers, width) || (buffers[width] = Matrix{T}(undef, width, k))
        piece = buffers[width]
        copyto!(piece, view(U, cols, :))
        mul!(V, chunk, piece, one(T), one(T))
    end
    return V
end

"""
    warm_up_forward(target, k, width, ::Type{T})

Run the calls of one round of `run_forward_rounds` once on `target`,
through `timed_run` as `timed` calls them, and print nothing.
"""
function warm_up_forward(target::BenchTarget, k::Int, width::Int,
                         ::Type{T}) where T
    U = randn(Xoshiro(0), T, target.n, k)
    V = Matrix{T}(undef, target.m, k)
    sla = SnpLinAlg{T}(SnpArray(target.path); center=true, scale=true,
                       impute=true)
    timed_run(mul!, V, sla, U)
    for readers in (1, SnpArrays._default_reader_count())
        stream = SnpLinAlgStream{T}(target.path; m=target.m, width=width,
                                    readers=readers, center=true, scale=true,
                                    impute=true)
        timed_run(forward_sweep!, V, stream, U)
    end
    return nothing
end

"""
    run_forward_rounds(target, k, width, passes, ::Type{T})

Run `passes` rounds of the mapped `A * U` and the readers=1 and
readers=default streamed forward sweeps, checking each streamed result
against the mapped result, and print the per-round times and ratios.
"""
function run_forward_rounds(target::BenchTarget, k::Int, width::Int,
                            passes::Int, ::Type{T}) where T
    println()
    m = target.m
    n = target.n
    U = randn(Xoshiro(2), T, n, k)
    V_map = Matrix{T}(undef, m, k)
    V_s1 = Matrix{T}(undef, m, k)
    V_sd = Matrix{T}(undef, m, k)
    default_readers = SnpArrays._default_reader_count()
    stream1 = SnpLinAlgStream{T}(target.path; m=m, width=width, readers=1,
                                 center=true, scale=true, impute=true)
    stream_default = SnpLinAlgStream{T}(target.path; m=m, width=width,
                                        readers=default_readers, center=true,
                                        scale=true, impute=true)
    sla = SnpLinAlg{T}(SnpArray(target.path); center=true, scale=true,
                       impute=true)
    tol = relative_tolerance(T, m, n)
    t_map = Vector{Float64}(undef, passes)
    t_s1 = Vector{Float64}(undef, passes)
    t_sd = Vector{Float64}(undef, passes)
    for round in 1:passes
        t_map[round] = timed("mapped A*U (round $round)", target, mul!,
                             V_map, sla, U)
        for (label, stream, V, t) in
            (("readers=1", stream1, V_s1, t_s1),
             ("readers=$default_readers", stream_default, V_sd, t_sd))
            t[round] = timed("streamed A*U $label (round $round)", target,
                             forward_sweep!, V, stream, U)
            err = norm(V - V_map) / norm(V_map)
            println("correctness A*U $label (round $round): rel err = ", err,
                    " (tol = ", tol, ")")
            err < tol || error("streamed A*U $label correctness check " *
                               "failed: rel err $err >= tol $tol")
        end
    end
    println()
    print_table_header(stdout, FORWARD_TABLE)
    for round in 1:passes
        print_table_row(
            stdout, FORWARD_TABLE, string(round),
            @sprintf("%.3f", t_map[round]), @sprintf("%.3f", t_s1[round]),
            @sprintf("%.3f", t_sd[round]),
            @sprintf("%.3f", t_sd[round] / t_map[round]),
            @sprintf("%.3f", t_sd[round] / t_s1[round]),
        )
    end
    println()
    @printf("A*U median ratio streamed(default)/mapped = %.3f\n",
            median(t_sd ./ t_map))
    return nothing
end

"""
    refill_once!(buffer)

Zero `buffer`'s cached counts and refill its statistics, timing only the
refill stage.
"""
function refill_once!(buffer::SnpLinAlg)
    fill!(buffer.s.columncounts, 0)
    fill!(buffer.s.rowcounts, 0)
    SnpArrays._refill_statistics!(buffer)
    return buffer
end

"""
    print_stage(stage, low, middle, high)

Print one row of the chunk-stage table from the minimum, median, and maximum
seconds.
"""
function print_stage(stage::AbstractString, low::Float64, middle::Float64,
                     high::Float64)
    print_table_row(stdout, STAGE_TABLE, stage, @sprintf("%.4f", low),
                    @sprintf("%.4f", middle), @sprintf("%.4f", high))
    return nothing
end

"""
    read_chunk_seek!(io, buffer)

Seek `io` to the first chunk's byte offset, then read and refill it, so
repeated timed calls always re-read the same chunk.
"""
function read_chunk_seek!(io::IO, buffer::SnpLinAlg)
    seek(io, 3)
    return SnpArrays._read_chunk_serial!(io, buffer)
end

"""
    run_chunk_stages(target, k, width, ::Type{T})

Time the individual stages of preparing and using the first chunk: the
serial and parallel read (each including the statistics refill), the
count and refill stages alone, and the AᵀY and AU products.
"""
function run_chunk_stages(target::BenchTarget, k::Int, width::Int,
                          ::Type{T}) where T
    println()
    m = target.m
    drows = (m + 3) >> 2
    readers = SnpArrays._default_reader_count()
    Y = randn(Xoshiro(1), T, m, k)
    buffer = SnpArrays._make_chunk_buffer(T, m, width, SnpArrays.ADDITIVE_MODEL,
                                    true, true, true)
    counts = zeros(Int, 4, width)
    piece = Matrix{T}(undef, width, k)
    V = Matrix{T}(undef, m, k)

    print_table_header(stdout, STAGE_TABLE)
    io = open(target.path, "r")
    (min1, med1, max1) = benchmark_call(read_chunk_seek!, io, buffer)
    print_stage("read+refill readers=1", min1, med1, max1)

    handles = [open(target.path, "r") for _ in 1:readers]
    (minD, medD, maxD) = benchmark_call(SnpArrays._read_chunk_parallel!,
                                        handles, buffer, 3, drows)
    print_stage("read+refill readers=D", minD, medD, maxD)

    (minc, medc, maxc) = benchmark_call(SnpArrays._column_counts!, counts,
                                        buffer.s)
    print_stage("count", minc, medc, maxc)

    (minr, medr, maxr) = benchmark_call(refill_once!, buffer)
    print_stage("refill", minr, medr, maxr)

    (mina, meda, maxa) = benchmark_call(mul!, piece, transpose(buffer), Y)
    print_stage("AtY", mina, meda, maxa)

    (minu, medu, maxu) = benchmark_call(mul!, V, buffer, piece)
    print_stage("AU", minu, medu, maxu)
    println()
    println("P2 chunk count stage median = ", medc, " s")

    for handle in handles
        close(handle)
    end
    close(io)
    return nothing
end

function main()
    path = argument(1, "")
    isempty(path) &&
        throw(ArgumentError("usage: stream_large_m.jl bed_path [k] " *
                            "[width] [passes] [T]"))
    k = parse(Int, argument(2, "8"))
    width = parse(Int, argument(3, "4096"))
    passes = parse(Int, argument(4, "2"))
    T = argument(5, "Float32") == "Float64" ? Float64 : Float32

    fam_path = replace(path, ".bed" => ".fam")
    bim_path = replace(path, ".bed" => ".bim")
    m = open(countlines, fam_path)
    n = open(countlines, bim_path)
    target = BenchTarget(path, m, n)

    print_header(target, k, width, passes, T)

    warmup_path = joinpath(mktempdir(), "warmup.bed")
    W = warmup_genotypes(m)
    write_bed(warmup_path, W)
    warmup = BenchTarget(warmup_path, m, size(W, 2))
    warm_up_rounds(warmup, k, width, T)

    (t_scan, t_map, t_s1, t_sd) = run_rounds(target, k, width, passes, T)
    print_summary(t_map, t_s1, t_sd, t_scan, passes)

    GC.gc()

    warm_up_forward(warmup, k, width, T)
    run_forward_rounds(target, k, width, passes, T)

    GC.gc()

    run_chunk_stages(target, k, width, T)

    return nothing
end

main()
