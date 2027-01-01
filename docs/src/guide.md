# Guide

## How the compression works

1. **Normalize.** Each vector is stored as its length plus a unit direction.
2. **Random rotation.** A deterministic globally-permuted block-Hadamard transform (two
   rounds of ChaCha8-seeded permutation, ±1 sign flip, and a normalized Walsh–Hadamard
   butterfly per block) makes each coordinate follow a known near-Gaussian marginal.
3. **Lloyd–Max codebook.** Optimal scalar-quantizer boundaries and centroids are solved once
   from Beta((d−1)/2, (d−1)/2) — no data training.
4. **TQ+ calibration (optional).** `calibrate!(index, sample)` fits two scalars per coordinate
   (shift and scale) so anisotropic data matches the codebook's target distribution; every
   stored row is re-encoded.
5. **Bit-pack.** Codes are packed into a 32-vector blocked layout, one code byte per byte
   group per lane.
6. **Length renormalization.** Each vector stores `||v|| / ⟨u, x̂⟩`, which removes the
   quantization bias from the inner-product estimator.

Search rotates the query once, builds u8 nibble lookup tables quantized exactly as the Rust
kernels do, scans the blocked codes with integer accumulation, applies the per-query
scale/bias, and multiplies each candidate by its stored renormalization scale.

## Filtering

Filtering happens inside the scan. A slot `Bool` mask (or an id allowlist) short-circuits
whole 32-vector blocks with no allowed slots, and non-allowed individual slots are dropped
before heap insertion, so `k_eff = min(k, n, n_allowed)` and no over-fetch happens.

```julia
# positional index: one Bool per slot
mask = falses(length(index)); mask[allowed_slots] .= true
scores, slots = search(index, Q, 10; mask = mask)

# id map: external ids, deduplicated; an empty or unknown id errors
scores, ids = search(idmap, Q, 10; allowlist = allowed_ids)
```

## Staged search (opt-in)

`search(index, Q, k; staged = true)` uses a sign-plane prefilter on 4-bit indexes with at
least 32,768 allowed slots and a shortlist of `max(256, 20k)` (`max(256, 16k)` from
`k = 64`) at most 1/128 of them: a one-bit-per-coordinate sign plane of the codes (a
quarter of the 4-bit code bytes) is scanned first to keep that shortlist, which is then
rescored with the classic kernels. Returned scores are bit-identical to the exhaustive
scan's; the set of returned slots is approximate (a vector outside the shortlist cannot
come back). It closely tracks the exhaustive scan on structured embeddings and differs
more on structureless data. It falls back to the exhaustive scan for bit widths 2 and 3,
below the size threshold, and when the shortlist is too large a share of the index (large
`k` or a sparse mask). The default `staged = false` is the exact exhaustive scan. The sign
plane is cached on the index and invalidated by every mutation.

Measured at 100k × 768, 4-bit, `k = 10`: single query 1.49 → 1.07 ms; batch search is at
parity with the exhaustive four-query kernel (0.21 vs 0.20–0.21 ms/query at 16 threads).
At `k = 64` the shortlist no longer pays and the gate keeps the exhaustive scan; 2-bit
staged measured slower than exhaustive and is gated off.

## Input validation

Invalid input (NaN, ±Inf, `|x| ≥ 1e16`) is rejected with typed errors; the zero vector is
stored with score 0 and ranks last. Both index types are safe for concurrent `search` calls.
Use `first_invalid_coord(values, dim)` to locate the first offending coordinate (1-based)
before calling `add!`.

## Layout and precision notes

* The public API takes `n × dim` `Float32` matrices (the numpy/FAISS convention). Julia
  arrays are column-major, so an encode row is strided. The encode path copies each row once
  into a contiguous worker buffer; transposing the whole matrix first measured *slower* than
  the strided copy (3.8 µs/row for `permutedims` vs 1.5 µs/row saved on 100k × 768), so it is
  deliberately not done.
* Stored codes use a 32-vector blocked layout so every scan loop walks contiguous bytes (one
  32-byte group per block per byte group).
* Hot paths are `Float32` end to end. `Float64` appears only where it mirrors the Rust
  arithmetic bit-for-bit: the per-vector reconstruction inner product, the calibration fit,
  and the off-line Lloyd-Max solve.

## Threading

Search and encode use `Threads.@spawn` / `Threads.@threads`. Start Julia with threads to use
them:

```bash
julia -t auto
```

Inside a multi-threaded run, a single query splits its block range across workers; a batch of
queries is scored two queries per code pass (staged searches parallelize per query). A
selective mask counts only the blocks it leaves allowed, so a sparse mask stays on the
calling thread instead of paying the pool handoff. No thread-count configuration leaks into
results: every row's score is computed by a fixed accumulation order, so results are
bit-identical regardless of the number of threads.

### Thread safety

Reading operations — `search`, `prepare`, `serialized_len`, `to_bytes`, `write_index`,
`write_idmap` and the accessors — are safe to call concurrently on a shared index. Mutating
operations — `add!`, `calibrate!`, `add_with_ids!`, `swap_remove!`, `remove!`, `empty!` —
require exclusive access: do not search or read an index while another task is mutating it.
This mirrors the Rust crate's `&self` / `&mut self` split. Indices are not `Task`-safe
containers the way `Channel` is; guard mutation with your own lock if needed.

## Persistence

Files are Julia-native, versioned (v2), little-endian, and carry a **CRC-32C** checksum
footer that is verified on load. Writes go to an exclusive temporary file in the destination
directory, fsynced and atomically renamed, and the directory is fsynced afterwards, so a
completed write survives a crash. Truncated or corrupted files raise `InvalidFileFormat`.
They are **not** byte-compatible with the Rust `.tv` format (see [Validation](validation.md));
`.tv` / `.tvim` are used only by convention.

```julia
write_index("index.tv", index);    loaded = load_index("index.tv")
write_idmap("index.tvim", idmap);  loaded = load_idmap("index.tvim")

buf = to_bytes(index);             copy  = from_bytes(TurboQuantIndex, buf)
serialized_len(index)              # exact on-disk length, without serializing
```

### Versioning

The package follows SemVer. The bit-exactness contracts are part of the public API: any
change to the stored codes, scales, calibration, rotation, codebook, or the file format's
bytes is a breaking change, as is any change to the exported surface. The Rust
cross-validation (`dev/validate.jl`) and the golden tests exist to catch those changes before
they ship.
