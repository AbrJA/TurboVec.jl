#!/usr/bin/env python3
"""FAISS rows for the TurboVec benchmark.

Reads the shared corpus written by ``bench/prep_data.jl`` and writes
``bench/results/faiss.tsv``.  Run through ``bench/runall.jl`` or directly
with the venv created by ``bench/setup.jl --faiss``::

    bench/.venv/bin/python bench/faiss/bench_faiss.py

Everything is inner product on unit vectors (cosine ranking), matching
the Julia adapters.
"""

import os
import tempfile
import time

import faiss
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
DATA = os.path.join(BENCH, "data")
RESULTS = os.path.join(BENCH, "results")

# Match the Julia adapters' -t 4 (override with FAISS_THREADS).
faiss.omp_set_num_threads(int(os.environ.get("FAISS_THREADS", "4")))

with open(os.path.join(DATA, "meta.txt")) as fh:
    meta = [int(x) for x in fh.read().split()]
n, dim, nq, k = meta[:4]

X = np.fromfile(os.path.join(DATA, "corpus.f32"), dtype=np.float32).reshape(n, dim)
Q = np.fromfile(os.path.join(DATA, "queries.f32"), dtype=np.float32).reshape(nq, dim)
truth = np.fromfile(os.path.join(DATA, "truth.i64"), dtype=np.int64).reshape(nq, k)


def recall(ids):
    hits = 0
    for i in range(nq):
        hits += len(set(ids[i].tolist()) & set(truth[i].tolist()))
    return hits / (nq * k)


def best_time(fn, reps=5):
    fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def index_bytes(index):
    fd, path = tempfile.mkstemp(suffix=".faiss")
    os.close(fd)
    try:
        faiss.write_index(index, path)
        return os.path.getsize(path)
    finally:
        os.remove(path)


os.makedirs(RESULTS, exist_ok=True)
with open(os.path.join(RESULTS, "faiss.tsv"), "w") as out:
    out.write("library\tconfig\tbuild_s\tquery_ms\trecall\tindex_bytes\tnote\n")

    def row(config, build_s, query_ms, rec, bytes_, note=""):
        out.write(
            f"FAISS\t{config}\t{build_s:.4f}\t{query_ms:.5f}\t{rec:.4f}"
            f"\t{bytes_}\t{note}\n"
        )

    # Exact baseline: brute force over the raw vectors.
    flat = faiss.IndexFlatIP(dim)
    t0 = time.perf_counter()
    flat.add(X)
    build = time.perf_counter() - t0
    rec = recall(flat.search(Q, k)[1])
    t = best_time(lambda: flat.search(Q, k))
    row("IndexFlatIP (exact)", build, t / nq * 1000, rec, index_bytes(flat),
        "brute force")

    # HNSW, comparable to the SimilaritySearch SearchGraph.
    hnsw = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 200
    t0 = time.perf_counter()
    hnsw.add(X)
    build = time.perf_counter() - t0
    for ef in (16, 64, 256):
        hnsw.hnsw.efSearch = ef
        rec = recall(hnsw.search(Q, k)[1])
        t = best_time(lambda: hnsw.search(Q, k))
        row(f"IndexHNSWFlat M=32 efC=200 efS={ef}", build, t / nq * 1000, rec,
            index_bytes(hnsw))

    # IVF + product quantization (trained, compressed codes). Two code
    # sizes: 16 and 32 bytes per vector (0.125 and 0.25 bytes/coord).
    for m, nprobes in ((16, (1, 8, 64)), (32, (1, 8, 64))):
        quantizer = faiss.IndexFlatIP(dim)
        ivfpq = faiss.IndexIVFPQ(quantizer, dim, 256, m, 8,
                                 faiss.METRIC_INNER_PRODUCT)
        t0 = time.perf_counter()
        ivfpq.train(X)
        train = time.perf_counter() - t0
        t0 = time.perf_counter()
        ivfpq.add(X)
        build = train + (time.perf_counter() - t0)
        for nprobe in nprobes:
            ivfpq.nprobe = nprobe
            rec = recall(ivfpq.search(Q, k)[1])
            t = best_time(lambda: ivfpq.search(Q, k))
            row(f"IndexIVFPQ nlist=256 m={m} nbits=8 nprobe={nprobe}",
                build, t / nq * 1000, rec, index_bytes(ivfpq))

print("wrote", os.path.join(RESULTS, "faiss.tsv"))
