# Prepare the benchmark environment:
#
#   julia bench/setup.jl            # Julia adapters
#   julia bench/setup.jl --faiss    # also create the Python FAISS venv
#
# The bench environment (Project.toml/Manifest.toml) and the Python venv
# are generated and gitignored; re-run this after changing dependencies.

using Pkg

const HERE = @__DIR__
const ROOT = dirname(HERE)

Pkg.activate(HERE)
Pkg.develop(path = ROOT)
Pkg.add(["SimilaritySearch", "NearestNeighborDescent", "Distances", "Printf"])

if "--faiss" in ARGS
    py = Sys.which("python3")
    py === nothing && error("python3 not found; install it or skip --faiss")
    venv = joinpath(HERE, ".venv")
    isfile(joinpath(venv, "bin", "python")) || run(`$py -m venv $venv`)
    run(`$(joinpath(venv, "bin", "pip")) install --quiet --upgrade pip faiss-cpu numpy`)
    println("FAISS python env ready: ", venv)
end

println("bench environment ready. Next:")
println("  julia --project=$HERE $(joinpath(HERE, "prep_data.jl"))")
println("  julia --project=$HERE $(joinpath(HERE, "runall.jl"))")
