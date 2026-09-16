using Documenter, SnpArrays

makedocs(
    format = Documenter.HTML(canonical = "https://OpenMendel.github.io/SnpArrays.jl/stable"),
    sitename = "SnpArrays.jl",
    authors = "Hua Zhou",
    checkdocs = :exports,
    warnonly = [:missing_docs],
    pages = [
        "SnpArrays.jl Tutorial" => "index.md",
        "SnpLinAlg" => "snplinalg.md",
        "SnpLinAlg design" => "snplinalg_design.md",
        "Linear Algebra Benchmarks" => "linalg.md",
        "API Reference" => "api.md"
    ]
)

deploydocs(
    repo = "github.com/OpenMendel/SnpArrays.jl.git"
)
