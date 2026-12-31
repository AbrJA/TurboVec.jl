# Run every available adapter in its own process (each library gets a
# clean namespace and its own memory accounting), then combine the rows
# into results/results.md.
#
#   julia --project=bench bench/prep_data.jl   # once
#   julia --project=bench bench/runall.jl
#
# Adapters whose packages (or the FAISS Python env) are missing are
# skipped with a note.

include("common.jl")
using Dates

const HERE = @__DIR__

function run_adapter(script::String)
    println("== running ", script)
    run(`$(Base.julia_cmd()) --project=$HERE -t 4 $(joinpath(HERE, script))`)
end

run_adapter("run_turbo.jl")
Base.find_package("SimilaritySearch") !== nothing &&
    run_adapter("run_similaritysearch.jl")
Base.find_package("NearestNeighborDescent") !== nothing &&
    run_adapter("run_nndescent.jl")

py = get(ENV, "FAISS_PYTHON", joinpath(HERE, ".venv", "bin", "python"))
if isfile(py)
    println("== running faiss/bench_faiss.py")
    run(`$py $(joinpath(HERE, "faiss", "bench_faiss.py"))`)
else
    println("== skipping FAISS (no python env; run `julia bench/setup.jl --faiss`)")
end

rows = String[]
for f in sort(readdir(RESULTS_DIR))
    endswith(f, ".tsv") || continue
    lines = readlines(joinpath(RESULTS_DIR, f))
    isempty(lines) && continue
    append!(rows, lines[2:end])
end

meta = load_meta()
io = open(joinpath(RESULTS_DIR, "results.md"), "w")
println(io, "# Benchmark results")
println(io)
println(io, "- Corpus: $(meta.n) × $(meta.dim) unit vectors, $(meta.nq) queries, k = $(meta.k)")
println(io, "- Machine: ", Sys.CPU_NAME, " (", Sys.CPU_THREADS, " threads), Julia ", VERSION)
println(io, "- Generated: ", now())
println(io)
println(io, "| Library | Config | Build (s) | Query (ms/q) | Recall@$(meta.k) | Index size | Note |")
println(io, "| --- | --- | --- | --- | --- | --- | --- |")
for line in rows
    p = split(line, '\t')
    length(p) >= 6 || continue
    note = length(p) >= 7 ? p[7] : ""
    println(io, "| ", p[1], " | ", p[2], " | ", p[3], " | ", p[4], " | ", p[5],
            " | ", fmt_bytes(parse(Int, p[6])), " | ", note, " |")
end
close(io)
println()
print(read(joinpath(RESULTS_DIR, "results.md"), String))
