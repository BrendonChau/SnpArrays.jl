# Helpers shared by the benchmark scripts: arguments, reports, and timing.
using BenchmarkTools
using Dates
using Printf
using Random
using SnpArrays

"""
    DEFAULT_M

Number of samples in the default simulated genotypes.
"""
const DEFAULT_M = 8192

"""
    DEFAULT_N

Number of SNPs in the default simulated genotypes.
"""
const DEFAULT_N = 49152

"""
    WARMUP_COLUMNS

Fewest SNPs in the matrix `warmup_genotypes` returns.
"""
const WARMUP_COLUMNS = 64

"""
    argument(position, default) -> String

Return command-line argument `position`, or `default` when it is absent or
empty.
"""
function argument(position::Int, default::AbstractString)
    length(ARGS) >= position || return String(default)
    return isempty(ARGS[position]) ? String(default) : ARGS[position]
end

"""
    has_fork_internals() -> Bool

Return whether the loaded SnpArrays has the register-tiled schedulers.
"""
has_fork_internals() = isdefined(SnpArrays, :_snparray_AX_spawn_tasks!)

"""
    emit(io, line)

Print `line` to `stdout` and to `io`, once when `io === stdout`, then flush
`io`.
"""
function emit(io::IO, line::AbstractString)
    io === stdout || println(line)
    println(io, line)
    flush(io)
    return nothing
end

"""
    Table(headers, widths, right)

Markdown table whose column `j` is padded to `widths[j]` display columns,
right-aligned where `right[j]`; a width below its header's is raised to it.
"""
struct Table
    headers::Vector{String}
    widths::Vector{Int}
    right::Vector{Bool}
    function Table(
        headers::Vector{String},
        widths::Vector{Int},
        right::Vector{Bool},
    )
        length(headers) == length(widths) == length(right) ||
            throw(DimensionMismatch("one width and alignment per header"))
        return new(headers, max.(widths, textwidth.(headers)), right)
    end
end

"""
    pad_cell(cell, width, right) -> String

Pad `cell` with spaces to `width` display columns; a longer cell is kept
whole.
"""
function pad_cell(cell::AbstractString, width::Int, right::Bool)
    spaces = " "^max(width - textwidth(cell), 0)
    return right ? spaces * cell : cell * spaces
end

"""
    table_row(table, cells...) -> String

Return one row of `table` from the formatted `cells`.
"""
function table_row(table::Table, cells::AbstractString...)
    length(cells) == length(table.headers) || throw(DimensionMismatch(
        "$(length(cells)) cells for $(length(table.headers)) columns",
    ))
    padded = [pad_cell(cells[j], table.widths[j], table.right[j])
              for j in eachindex(table.headers)]
    return "| " * join(padded, " | ") * " |"
end

"""
    print_table_header(io, table)

Print the header row of `table` and the separator row with its alignment
markers.
"""
function print_table_header(io::IO, table::Table)
    emit(io, table_row(table, table.headers...))
    rules = [table.right[j] ? "-"^(table.widths[j] + 1) * ":" :
             ":" * "-"^(table.widths[j] + 1)
             for j in eachindex(table.headers)]
    emit(io, "|" * join(rules, "|") * "|")
    return nothing
end

"""
    print_table_row(io, table, cells...)

Print one row of `table` from the formatted `cells`.
"""
function print_table_row(io::IO, table::Table, cells::AbstractString...)
    emit(io, table_row(table, cells...))
    return nothing
end

"""
    ENVIRONMENT_TABLE

The `| Fact | Value |` table every script prints its environment in.
"""
const ENVIRONMENT_TABLE = Table(["Fact", "Value"], [29, 44], [false, false])

"""
    print_fact(io, name, value)

Print one row of the environment table.
"""
function print_fact(io::IO, name::AbstractString, value)
    print_table_row(io, ENVIRONMENT_TABLE, name, "`$(value)`")
    return nothing
end

"""
    report_path(dir, name) -> String

Create `dir` and return the path of the report `<name>_<timestamp>.md` in
it; an existing file at that path is an error.
"""
function report_path(dir::AbstractString, name::AbstractString)
    stamp = Dates.format(now(), "yyyymmdd-HHMMSS")
    path = joinpath(dir, "$(name)_$(stamp).md")
    ispath(path) && error("$(path) exists; wait a second or remove it")
    mkpath(dir)
    return path
end

"""
    print_environment(io)

Print the `| Fact | Value |` table header and the facts every script reports.
"""
function print_environment(io::IO)
    print_table_header(io, ENVIRONMENT_TABLE)
    print_fact(io, "SnpArrays", has_fork_internals() ? "fork" : "upstream")
    print_fact(io, "threads", Threads.nthreads())
    print_fact(io, "Sys.CPU_NAME", Sys.CPU_NAME)
    print_fact(io, "Sys.ARCH", Sys.ARCH)
    print_fact(io, "VERSION", VERSION)
    print_fact(io, "pkgdir", pkgdir(SnpArrays))
    isdefined(SnpArrays, :VECTOR_BYTES) &&
        print_fact(io, "VECTOR_BYTES", SnpArrays.VECTOR_BYTES[])
    isdefined(SnpArrays, :ATX_TILE_COLUMNS) &&
        print_fact(io, "ATX_TILE_COLUMNS", SnpArrays.ATX_TILE_COLUMNS[])
    return nothing
end

"""
    print_peak_rss(io)

Print the `## Peak RSS` section.
"""
function print_peak_rss(io::IO)
    emit(io, "")
    emit(io, "## Peak RSS")
    emit(io, "")
    emit(io, @sprintf("%.0f MiB", Sys.maxrss() / 2^20))
    return nothing
end

"""
    relative_tolerance(::Type{T}, m, n) -> T

Return the relative error two computations of an `m x n` product in `T` may
differ by.
"""
function relative_tolerance(::Type{T}, m::Integer, n::Integer) where T
    return 32 * sqrt(T(max(m, n))) * eps(T)
end

"""
    write_bed(path, G) -> path

Write `G` as `path`, plus the `.fam` and `.bim` files that `SnpArray` and
`SnpLinAlgStream` read the sample and SNP counts from.
"""
function write_bed(path::AbstractString, G::SnpArray)
    write_fam(path, size(G, 1))
    write_bim(path, size(G, 2))
    io = open(path, "w")
    write(io, 0x1b6c)
    write(io, 0x01)
    write(io, G.data)
    close(io)
    return path
end

"""
    write_fam(bed, m)

Write the `.fam` file of `m` samples beside `bed`.
"""
function write_fam(bed::AbstractString, m::Int)
    io = open(splitext(bed)[1] * ".fam", "w")
    for i in 1:m
        println(io, "$(i)\t$(i)\t0\t0\t0\t-9")
    end
    close(io)
    return nothing
end

"""
    write_bim(bed, n)

Write the `.bim` file of `n` SNPs beside `bed`.
"""
function write_bim(bed::AbstractString, n::Int)
    io = open(splitext(bed)[1] * ".bim", "w")
    for j in 1:n
        println(io, "1\tsnp$(j)\t0\t$(j)\tA\tG")
    end
    close(io)
    return nothing
end

"""
    default_prefix(m, n) -> String

Return the path, without extension, of the simulated `m x n` genotypes that
the scripts share by default.
"""
function default_prefix(m::Int, n::Int)
    return joinpath(tempdir(), "snparrays_benchmark_$(m)x$(n)")
end

"""
    simulate_genotypes!(rng, G, mafs, rates) -> G

Fill `G` with genotypes drawn at `mafs`, then set `rates` of each SNP missing.
"""
function simulate_genotypes!(
    rng::AbstractRNG,
    G::SnpArray,
    mafs::Vector{Float64},
    rates::Vector{Float64},
)
    SnpArrays.simulate!(rng, G, mafs)
    SnpArrays.simulate_missing!(rng, G, rates)
    return G
end

"""
    benchmark_genotypes(rng, m, n) -> (G, mafs, rates)

Return an unfilled `m x n` `SnpArray` with MAFs drawn uniformly on
[0.05, 0.5] from `rng` and a 1% missing rate per SNP.
"""
function benchmark_genotypes(rng::AbstractRNG, m::Int, n::Int)
    mafs = 0.05 .+ 0.45 .* rand(rng, n)
    return SnpArray(undef, m, n), mafs, fill(0.01, n)
end

"""
    simulate_bed(io, path, m, n)

Simulate `m x n` genotypes from `Xoshiro(1)`, time it, and write them to
`path` with its `.fam` and `.bim` files.
"""
function simulate_bed(io::IO, path::AbstractString, m::Int, n::Int)
    rng = Xoshiro(1)
    G, mafs, rates = benchmark_genotypes(rng, m, n)
    W, warmup_mafs, warmup_rates = benchmark_genotypes(Xoshiro(0), 8, 8)
    simulate_genotypes!(Xoshiro(0), W, warmup_mafs, warmup_rates)
    seconds, compile_seconds = timed_run(simulate_genotypes!, rng, G, mafs,
                                         rates)
    emit(io, @sprintf(
        "Simulated %d x %d genotypes in %.3e s (compile %.3e s).",
        m, n, seconds, compile_seconds,
    ))
    write_bed(path, G)
    return nothing
end

"""
    load_genotypes(io, m, n, prefix) -> SnpArray

Read `<prefix>.bed`, simulating it first if absent. An existing file is never
overwritten, so a fork run and a registered-package run read the same
genotypes; one of the wrong size is an error.
"""
function load_genotypes(io::IO, m::Int, n::Int, prefix::AbstractString)
    path = prefix * ".bed"
    if isfile(path)
        filesize(path) == 3 + cld(m, 4) * n || error(
            "$(path) has $(filesize(path)) bytes, not the $(3 + cld(m, 4) * n)",
            " of an $(m) x $(n) genotype matrix; remove it or change m, n",
        )
        isfile(prefix * ".fam") || write_fam(path, m)
        isfile(prefix * ".bim") || write_bim(path, n)
        emit(io, "Reusing `$(path)`.")
    elseif isdefined(SnpArrays, :simulate)
        simulate_bed(io, path, m, n)
    else
        error("$(path) is missing and this SnpArrays has no `simulate`; run ",
              "the fork first to create it")
    end
    G = SnpArray(path)
    size(G) == (m, n) || error("$(path) holds a $(size(G)) matrix, not ",
                               "$((m, n)); check its .fam file")
    return G
end

"""
    bed_or_default(io, bed) -> String

Return `bed`, or when it is empty the default simulated `.bed`, creating it
through `load_genotypes` if needed.
"""
function bed_or_default(io::IO, bed::AbstractString)
    isempty(bed) || return String(bed)
    prefix = default_prefix(DEFAULT_M, DEFAULT_N)
    load_genotypes(io, DEFAULT_M, DEFAULT_N, prefix)
    return prefix * ".bed"
end

"""
    warmup_columns(m) -> Int

Return the SNP count of the warm-up matrix for `m` samples: `WARMUP_COLUMNS`,
or enough SNPs that counting genotypes takes its threaded path.
"""
function warmup_columns(m::Int)
    isdefined(SnpArrays, :COUNT_TASK_MIN_BYTES) || return WARMUP_COLUMNS
    # Smaller packed data is counted serially, and a file above the
    # threshold would compile the threaded path inside a timed call.
    threaded = cld(SnpArrays.COUNT_TASK_MIN_BYTES, (m + 3) >> 2)
    return max(WARMUP_COLUMNS, threaded)
end

"""
    warmup_genotypes(m) -> SnpArray

Return `m x warmup_columns(m)` genotypes simulated as in `simulate_bed`, for
warm-up calls before a single timed run.
"""
function warmup_genotypes(m::Int)
    rng = Xoshiro(0)
    G, mafs, rates = benchmark_genotypes(rng, m, warmup_columns(m))
    return simulate_genotypes!(rng, G, mafs, rates)
end

"""
    matrix_variant(::Type{T}, m, k) -> String

Return the label of the kernel `mul!` uses for `A*X` with `k` columns.
"""
function matrix_variant(::Type{T}, m::Int, k::Int) where T
    isdefined(SnpArrays, :_uses_lookup_kernel) || return "mul!"
    return SnpArrays._uses_lookup_kernel(T, m, k) ? "mul! (lookup)" :
           "mul! (register-tiled)"
end

"""
    benchmark_call(f!, args...; samples = 5) -> (minimum, median, maximum)

Time `samples` calls of `f!(args...)` in seconds, after one untimed call.
"""
function benchmark_call(f!::F, args...; samples::Int = 5) where F
    # The budget is large so that `samples` ends the run, not `seconds`.
    trial = @benchmark $f!($args...) evals = 1 samples = samples seconds = 1.0e6
    times = trial.times ./ 1e9
    return minimum(times), median(times), maximum(times)
end

"""
    timed_run(f, args...; kwargs...) -> (seconds, compile_seconds)

Call `f(args...; kwargs...)` once and return its wall time and the compile
time `@timed` records during it.
"""
function timed_run(f::F, args...; kwargs...) where F
    # Collect first, so garbage from earlier calls is not collected in `f`.
    GC.gc()
    stats = @timed f(args...; kwargs...)
    return stats.time, stats.compile_time
end
