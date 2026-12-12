# Benchmark the SnpLinAlg mul! kernels, the register-tile height MR, and the
# lookup kernel, so AVX2 and AVX-512 nodes can be compared with each other and
# with the registered SnpArrays (LoopVectorization kernels).
#
#     julia -t N --project=benchmark benchmark/linalg_kernels.jl \
#       [m] [n] [prefix] [results_dir]
#
# Each product is timed with BenchmarkTools: one untimed call, then 5 samples.
# The report is also written to a timestamped markdown file in `results_dir`,
# with the register-tile assembly in two `.s` files beside it. An empty string
# selects the default of an argument.
# Defaults: m = 8192, n = 49152, prefix = `default_prefix(m, n)` in
# `common.jl` (under `tempdir()`), results_dir = `results/` next to this
# script.
#
# Run the fork first; it simulates `<prefix>.bed` and `<prefix>.fam`. Then run
# the registered package on the same files from a second process:
#
#     julia -t 12 --project=benchmark \
#       benchmark/linalg_kernels.jl 8192 49152 /tmp/lk
#     julia -t 12 --project=/path/to/scratch \
#       benchmark/linalg_kernels.jl 8192 49152 /tmp/lk
#
# The upstream run skips the fork-only rows and the generated-code step. Compare
# the `sum(abs2)` rows of the two runs before comparing timings.
using InteractiveUtils
using LinearAlgebra
using Printf
using Random
using SnpArrays
include(joinpath(@__DIR__, "common.jl"))

const M = parse(Int, argument(1, string(DEFAULT_M)))
const N = parse(Int, argument(2, string(DEFAULT_N)))
const PREFIX = argument(3, default_prefix(M, N))
const RESULTS_DIR = argument(4, joinpath(@__DIR__, "results"))
const TILE_ROWS = (1, 2, 4, 6, 8)
const RHS_COUNTS = (8, 32, 128)

"""
    TILE_TABLE

Columns of the tile-size table.
"""
const TILE_TABLE = Table(
    ["Type", "Product", "k", "row_step", "column_step", "rhs_step",
     "register tile"],
    [7, 7, 4, 8, 11, 8, 13],
    [false, false, true, true, true, true, false],
)

"""
    TIMING_TABLE

Columns of the timing table.
"""
const TIMING_TABLE = Table(
    ["Type", "Product", "k", "Variant", "min ms", "median ms", "GFMA/s"],
    [7, 7, 4, 21, 9, 9, 8],
    [false, false, true, false, true, true, true],
)

"""
    AGREEMENT_TABLE

Columns of the cross-package table.
"""
const AGREEMENT_TABLE = Table(["Product", "sum(abs2)"], [7, 24], [false, true])

"""
    CODE_TABLE

Columns of the generated-code table.
"""
const CODE_TABLE = Table(
    ["File", "Lines with vfmadd or fmla"], [60, 25], [false, true],
)

"""
    print_header(io, m, n)

Print the environment facts as a markdown table.
"""
function print_header(io::IO, m::Int, n::Int)
    emit(io, "")
    print_environment(io)
    print_fact(io, "m, n", "m = $(m), n = $(n)")
    if isdefined(SnpArrays, :_register_tile_shape)
        for T in (Float32, Float64)
            print_fact(io, "_register_tile_shape($(T))",
                       SnpArrays._register_tile_shape(T))
        end
    end
    return nothing
end

"""
    default_tile_rows(::Type{T}, product) -> Int

Return the register-tile height `mul!` uses for `product` (`"A*X"` or
`"Aᵀ*X"`) with element type `T`.
"""
function default_tile_rows(::Type{T}, product::AbstractString) where T
    product == "Aᵀ*X" && isdefined(SnpArrays, :ATX_TILE_COLUMNS) &&
        return SnpArrays.ATX_TILE_COLUMNS[]
    return SnpArrays._register_tile_shape(T)[1]
end

"""
    print_steps(io, ::Type{T}, product, k, steps, tile)

Print one row of the tile-size table; `steps` is `(row_step, column_step,
rhs_step)` and `tile` the register tile.
"""
function print_steps(
    io::IO,
    ::Type{T},
    product::AbstractString,
    k::Int,
    steps::NTuple{3, Int},
    tile::AbstractString,
) where T
    print_table_row(io, TILE_TABLE, string(T), product, string(k),
                    string(steps[1]), string(steps[2]), string(steps[3]),
                    tile)
    return nothing
end

"""
    print_tile_table(io, m, n)

Print the cache tile sizes (samples, SNPs, and rhs columns per block) and the
`MR x 2W` register tile of every product timed below.
"""
function print_tile_table(io::IO, m::Int, n::Int)
    emit(io, "")
    emit(io, "## Tile sizes")
    emit(io, "")
    print_table_header(io, TILE_TABLE)
    for T in (Float32, Float64)
        rows = SnpArrays._snparray_ax_row_step(T, m)
        print_steps(io, T, "A*x", 1, (rows, n, 1), "none")
        rows, columns = SnpArrays._snparray_atx_steps(T, n)
        print_steps(io, T, "Aᵀ*y", 1, (rows, columns, 1), "none")
        for k in RHS_COUNTS
            lanes = 2 * SnpArrays._rhs_width(T, k)
            print_steps(io, T, "A*X", k, SnpArrays._snparray_AX_steps(T, m, k),
                        "$(default_tile_rows(T, "A*X")) x $(lanes)")
            print_steps(io, T, "Aᵀ*X", k,
                        SnpArrays._snparray_AtX_steps(T, n, k),
                        "$(default_tile_rows(T, "Aᵀ*X")) x $(lanes)")
        end
    end
    return nothing
end

"""
    print_row(io, ::Type{T}, product, k, variant, times, fmas)

Print one row of the timing table; `times` is `(minimum, median, maximum)` in
seconds.
"""
function print_row(
    io::IO,
    ::Type{T},
    product::AbstractString,
    k::Int,
    variant::AbstractString,
    times::NTuple{3, Float64},
    fmas::Float64,
) where T
    print_table_row(
        io, TIMING_TABLE, string(T), product, string(k), variant,
        @sprintf("%.3f", 1000 * times[1]), @sprintf("%.3f", 1000 * times[2]),
        @sprintf("%.2f", fmas / times[1] / 1e9),
    )
    return nothing
end

"""
    ax_register_tile!(out, operator, rhs, workspace, ::Val{MR}) -> out

Run the register-tiled branch of `_snparray_AX_schedule!` with `MR` rows.
"""
function ax_register_tile!(
    out::Matrix{T},
    operator::SnpLinAlg{T},
    rhs::Matrix{T},
    workspace::Vector{T},
    tile_rows::Val{MR},
) where {T <: AbstractFloat, MR}
    rows_filled = operator.s.m
    k = size(out, 2)
    fill!(out, zero(T))
    row_step, column_step, rhs_step =
        SnpArrays._snparray_AX_steps(T, rows_filled, k)
    lanes = SnpArrays._rhs_width(T, k)
    panel_length = 2lanes * column_step
    tasks = cld(rows_filled, row_step) * cld(k, rhs_step)
    SnpArrays._resize_workspace!(workspace, tasks * panel_length)
    return SnpArrays._snparray_AX_spawn_tasks!(
        out, operator.s.data, rhs, operator.values, rows_filled, workspace,
        row_step, column_step, rhs_step, panel_length, tile_rows, Val(lanes),
    )
end

"""
    AtX_register_tile!(out, operator, rhs, workspace, ::Val{MR}) -> out

Run the body of `_snparray_AtX_schedule!` over every SNP with `MR` columns.
"""
function AtX_register_tile!(
    out::Matrix{T},
    operator::SnpLinAlg{T},
    rhs::Matrix{T},
    workspace::Vector{T},
    tile_width::Val{MR},
) where {T <: AbstractFloat, MR}
    n = size(operator, 2)
    k = size(out, 2)
    fill!(out, zero(T))
    row_step, column_step, rhs_step = SnpArrays._snparray_AtX_steps(T, n, k)
    lanes = SnpArrays._rhs_width(T, k)
    panel_length = 2lanes * row_step
    tasks = cld(n, column_step) * cld(k, rhs_step)
    SnpArrays._resize_workspace!(workspace, tasks * panel_length)
    return SnpArrays._snparray_AtX_spawn_tasks!(
        out, operator.s.data, rhs, operator.values, operator.s.m, 1:n,
        workspace, row_step, column_step, rhs_step, panel_length, tile_width,
        Val(lanes),
    )
end

"""
    sweep_tiled!(io, driver!, out, expected, operator, rhs, workspace, product,
                 k)

Check the direct driver against `expected` for each `MR` in `TILE_ROWS`, time
it, and print its table rows.
"""
function sweep_tiled!(
    io::IO,
    driver!::F,
    out::Matrix{T},
    expected::Matrix{T},
    operator::SnpLinAlg{T},
    rhs::Matrix{T},
    workspace::Vector{T},
    product::AbstractString,
    k::Int,
) where {F, T}
    m, n = size(operator)
    for rows in TILE_ROWS
        tile = Val(rows)
        driver!(out, operator, rhs, workspace, tile)
        relative = norm(vec(out) .- vec(expected)) / norm(vec(expected))
        relative <= relative_tolerance(T, m, n) || error(
            "$(product) MR=$(rows) k=$(k) $(T) disagrees with mul!: ",
            "relative error $(relative)",
        )
        times = benchmark_call(driver!, out, operator, rhs, workspace, tile)
        default = rows == default_tile_rows(T, product) ? " (default)" : ""
        print_row(io, T, product, k, "tiled MR=$(rows)$(default)", times,
                  Float64(m) * n * k)
    end
    return nothing
end

"""
    run_type(io, ::Type{T}, G)

Print the table rows of every product for element type `T`.
"""
function run_type(io::IO, ::Type{T}, G::SnpArray) where T <: AbstractFloat
    m, n = size(G)
    operator = SnpLinAlg{T}(G; center = true, scale = true, impute = true)
    x = randn(Xoshiro(1), T, n)
    out = Vector{T}(undef, m)
    print_row(io, T, "A*x", 1, "mul!",
              benchmark_call(mul!, out, operator, x), Float64(m) * n)
    y = randn(Xoshiro(2), T, m)
    out_t = Vector{T}(undef, n)
    print_row(io, T, "Aᵀ*y", 1, "mul!",
              benchmark_call(mul!, out_t, transpose(operator), y),
              Float64(m) * n)
    workspace = T[]
    fork = has_fork_internals()
    for k in RHS_COUNTS
        X = randn(Xoshiro(3), T, n, k)
        Y = randn(Xoshiro(4), T, m, k)
        AX = Matrix{T}(undef, m, k)
        AtX = Matrix{T}(undef, n, k)
        fmas = Float64(m) * n * k
        print_row(io, T, "A*X", k, matrix_variant(T, m, k),
                  benchmark_call(mul!, AX, operator, X), fmas)
        expected_AX = copy(AX)
        fork && sweep_tiled!(io, ax_register_tile!, AX, expected_AX, operator,
                             X, workspace, "A*X", k)
        print_row(io, T, "Aᵀ*X", k, fork ? "mul! (register-tiled)" : "mul!",
                  benchmark_call(mul!, AtX, transpose(operator), Y), fmas)
        expected_AtX = copy(AtX)
        fork && sweep_tiled!(io, AtX_register_tile!, AtX, expected_AtX,
                             operator, Y, workspace, "Aᵀ*X", k)
    end
    return nothing
end

"""
    print_agreement(io, G)

Print `sum(abs2, ...)` of the four `Float64` products at `k = 8`, for
comparison between a fork run and an upstream run on the same `.bed`.
"""
function print_agreement(io::IO, G::SnpArray)
    m, n = size(G)
    k = 8
    operator = SnpLinAlg{Float64}(G; center = true, scale = true,
                                  impute = true)
    x = randn(Xoshiro(11), Float64, n)
    y = randn(Xoshiro(12), Float64, m)
    X = randn(Xoshiro(13), Float64, n, k)
    Y = randn(Xoshiro(14), Float64, m, k)
    emit(io, "")
    emit(io, "## Cross-package check")
    emit(io, "")
    emit(io, "Float64, k = 8.")
    emit(io, "")
    print_table_header(io, AGREEMENT_TABLE)
    products = (
        mul!(Vector{Float64}(undef, m), operator, x),
        mul!(Vector{Float64}(undef, n), transpose(operator), y),
        mul!(Matrix{Float64}(undef, m, k), operator, X),
        mul!(Matrix{Float64}(undef, n, k), transpose(operator), Y),
    )
    for (name, product) in zip(("A*x", "Aᵀ*y", "A*X", "Aᵀ*X"), products)
        print_table_row(io, AGREEMENT_TABLE, "`$(name)`",
                        @sprintf("%.17g", sum(abs2, product)))
    end
    return nothing
end

"""
    write_native(io, path, f, types)

Write the Intel-syntax native code of `f` for `types` to `path`, and print the
number of FMA instruction lines in it.
"""
function write_native(
    io::IO,
    path::AbstractString,
    f::Function,
    types::Type{<:Tuple},
)
    asm = open(path, "w")
    code_native(asm, f, types; syntax = :intel, debuginfo = :none)
    close(asm)
    fmas = count(Base.Fix1(occursin, r"vfmadd|fmla"), readlines(path))
    print_table_row(io, CODE_TABLE, "`$(basename(path))`", string(fmas))
    return nothing
end

"""
    write_generated_code(io, stem, G)

Write the `Float32` register-tile code at the host default `(MR, U = 2, W)`
to `<stem>_AX.s` and `<stem>_AtX.s`.
"""
function write_generated_code(io::IO, stem::AbstractString, G::SnpArray)
    operator = SnpLinAlg{Float32}(G; center = true, scale = true,
                                  impute = true)
    task = SnpArrays.RegisterTileTask(
        Matrix{Float32}(undef, 1, 1), operator.s.data, operator.values,
        Float32[], 0, 0,
    )
    tile = typeof(Val(default_tile_rows(Float32, "A*X")))
    transpose_tile = typeof(Val(default_tile_rows(Float32, "Aᵀ*X")))
    width = typeof(Val(SnpArrays._vector_width(Float32)))
    emit(io, "")
    emit(io, "## Generated code")
    emit(io, "")
    emit(io, "Generated code for `$(tile)` (`A*X`) and `$(transpose_tile)` " *
             "(`Aᵀ*X`), `Val{2}`, `$(width)`.")
    emit(io, "")
    print_table_header(io, CODE_TABLE)
    write_native(io, stem * "_AX.s", SnpArrays._snparray_AX_register_tile!,
                 Tuple{typeof(task), Int, UnitRange{Int}, UnitRange{Int},
                       tile, Val{2}, width})
    write_native(io, stem * "_AtX.s", SnpArrays._snparray_AtX_register_tile!,
                 Tuple{typeof(task), UnitRange{Int}, Int, UnitRange{Int},
                       transpose_tile, Val{2}, width})
    return nothing
end

function main()
    kind = has_fork_internals() ? "fork" : "upstream"
    path = report_path(RESULTS_DIR,
                       "linalg_kernels_$(Sys.CPU_NAME)_$(kind)")
    io = open(path, "w")
    emit(io, "# `linalg_kernels.jl` on $(Sys.CPU_NAME)")
    emit(io, "")
    emit(io, "## Environment")
    emit(io, "")
    G = load_genotypes(io, M, N, PREFIX)
    print_header(io, M, N)
    has_fork_internals() && print_tile_table(io, M, N)
    emit(io, "")
    emit(io, "## Timings")
    emit(io, "")
    print_table_header(io, TIMING_TABLE)
    for T in (Float32, Float64)
        run_type(io, T, G)
    end
    print_agreement(io, G)
    has_fork_internals() && write_generated_code(io, splitext(path)[1], G)
    print_peak_rss(io)
    close(io)
    println(path)
    return nothing
end

main()
