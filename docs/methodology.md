# Benchmark methodology

This page describes exactly what `uv run vecbench bench --preset full --report` measures and how. The code is in [`src/vecbench/bench.py`](../src/vecbench/bench.py); the definitions below are also stored inside every result file (`definitions` in `results/benchmark.json`).

## Question

How much retrieval quality (recall@10) does approximate search with HNSW or IVF give up, and how much latency, throughput, build time and memory does it save, compared with exact search? The answer depends on the parameters of each index, so the benchmark sweeps them instead of picking one setting.

## Data

- Synthetic only. `make_dataset` draws vectors from a seeded mixture of isotropic Gaussians ([`datasets.py`](../src/vecbench/datasets.py)).
- Cluster centers have an expected norm of about 1; each point adds Gaussian noise with an expected norm of about `spread`. `spread` therefore means the same at any dimension.
- Queries are fresh draws from the same mixture (separate random streams), never copies of database vectors.
- Full preset: 100,000 database vectors, 1,000 queries, 128 dimensions, 64 clusters, `spread` 0.5, seed 0.
- Vectors are L2-normalized; similarity is the inner product (cosine similarity).

Why `spread` 0.5: in a probe on the full dataset, `spread` 0.25 and 0.5 gave nearly the same recall curve and 1.0 was slightly harder; 0.5 keeps the clusters clearly separated. The probe is not a published result.

## Indexes

| Index | FAISS class | Parameters swept |
|---|---|---|
| Exact | `IndexFlatIP` | none |
| HNSW | `IndexHNSWFlat` (inner-product metric) | `M` ∈ {16, 32} × `efConstruction` ∈ {40, 200}; `efSearch` ∈ {10, 16, 32, 64, 128, 256, 512} |
| IVF | `IndexIVFFlat` (inner-product metric, exact `IndexFlatIP` coarse quantizer) | `nlist` ∈ {256, 1024}; `nprobe` ∈ {1, 2, 4, 8, 16, 32, 64} |

Every HNSW build gets the same `efSearch` sweep and every IVF build the same `nprobe` sweep, so the builds of one family are compared on equal terms. Both search parameters are passed per search call (`SearchParametersHNSW`, `SearchParametersIVF`); the index object is never mutated between cases.

`efSearch` must be at least `k`: with FAISS 1.16.1, `efSearch` 1 and `k` 10 returned 195 missing ids (`-1`) for 200 queries in a probe, so the code rejects `efSearch < k`.

`nprobe` must be between 1 and the smallest `nlist`: FAISS silently scans all `nlist` lists for a larger `nprobe`, which would repeat a case under another name.

Why these sweeps: in a probe on the full dataset (one run, not a published result), `nlist` 256 reached recall@10 0.997 at `nprobe` 8 and 1.000 at 16; `nlist` 1024 reached 0.993 at 16 and 1.000 at 32. `nprobe` 1 to 64 therefore spans low recall to saturation for both builds. FAISS k-means asks for at least 39 training vectors per cell, so `nlist` 4,096 would need 159,744 vectors; the data has 100,000.

## Training

IVF is the only index here that needs training. `index.train` runs k-means on the base vectors themselves: spherical k-means for the inner-product metric, 10 iterations, FAISS's fixed seed 1234, on a seeded sample of at most 256 vectors per cell. On one thread, two trainings on the same data give the same centroids and the same search results (checked in a probe and in the test suite).

## Ground truth and recall

- Ground truth: one exact `IndexFlatIP` batch search over all database vectors.
- recall@k = mean over queries of |approximate top-k ∩ exact top-k| / k. Ids are compared as sets; a missing id counts as a miss. k = 10.
- The exact index is also measured as a case; its recall must be 1.0 in every run.
- Empty result slots: IVF returns a missing id (`-1`) for every slot it cannot fill, when the `nprobe` probed lists hold fewer than k vectors in total. Each case records how many slots stayed empty in its batch search (`missing_ids`), and recall counts every empty slot as a miss.

## Protocol

1. Generate and normalize the data once.
2. Repeat 5 rounds. In each round, rebuild every index, then run every search setting on it (`efSearch` for HNSW, `nprobe` for IVF). The order of the indexes and of the search settings rotates by one position per round, so warm-up and drift do not favor one case. The executed order is stored in `run_order`.
3. For each case:
   - **Warm-up:** one untimed batch search, and 100 untimed single-query searches before the latency loop.
   - **Throughput:** one batch search call with all 1,000 queries on `search_threads` (1) threads. QPS = 1,000 / wall time.
   - **Latency:** 1,000 search calls with one query each, on 1 thread, timed with `time.perf_counter_ns` around the Python call, garbage collection disabled. Mean, p50, p95 and p99 per run (NumPy linear interpolation).
   - **Distance computations:** a separate untimed pass reads FAISS's counters and divides by the query count. HNSW: `faiss.cvar.hnsw_stats.ndis`. IVF: the `nlist` query-to-centroid distances of the exact coarse quantizer, plus `faiss.cvar.indexIVF_stats.ndis`, which counts only the distances to vectors in the probed lists (with every list probed it counts exactly 100,000 per query). Exact search computes 100,000 distances per query by construction.
4. Build time, on `build_threads` (1) thread:
   - **Training:** wall time of `index.train` (k-means, IVF only). Flat and HNSW need no training, so their training time is recorded as not applicable.
   - **Adding:** wall time of `index.add` (graph construction for HNSW, assignment of each vector to its nearest cell for IVF).
   - **Build total:** training plus adding, per run; its median and range are over these per-run totals.
5. Size: length of `faiss.serialize_index(index)` in bytes (vectors plus graph links for HNSW; vectors plus an 8-byte id per vector and the centroids for IVF).

## Validity checks

Each timed search is checked before its numbers are kept: the result shape is (queries × k), the query count is right, and for Flat and HNSW no id is missing. For IVF, missing ids are expected when the probed lists hold fewer than k vectors, so they are counted (see "Ground truth and recall") instead of failing the run. A failed check aborts the run and nothing is written. The result file is written atomically.

## Reporting

- Every metric is reported as the median over 5 runs and its min–max range. The per-run values are stored too.
- A difference smaller than the ranges is reported as "no measurable difference".
- Each chart shows the dataset, the hardware, the run count and the ranges.
- The README results section, the charts and `results/benchmark.json` are all generated by the same command. No number is typed by hand.

## Environment record

Each result stores: CPU model, logical CPU count, machine and OS string, Python, FAISS and NumPy versions, the default and the used thread counts, the `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` variables, load average at start and end, cache state (warm), git commit and whether tracked files had uncommitted changes, and start and finish times (UTC). It stores no host name and no file paths.

## Limitations

- **Synthetic data.** The noise inside each cluster is isotropic, so the data has its full 128 intrinsic dimensions locally. Real text or image embeddings usually have lower intrinsic dimension and are easier for HNSW. Treat the absolute recall values as specific to this data; the shape of the trade-off is the transferable part.
- **One machine.** A laptop CPU (Intel i7-1265U, 2 performance and 8 efficiency cores) under WSL2. The operating system decides which core type runs the benchmark and cannot be pinned reliably from inside WSL2. Power mode and temperature also move the numbers; the min–max ranges show how much.
- **Python overhead in latency.** Single-query latency includes the Python call into FAISS and the result arrays it allocates. This overhead is the same for every case and matters most for the fastest HNSW and IVF settings.
- **Tail percentiles.** p99 over 1,000 queries rests on the slowest 10 queries of each run.
- **Memory.** Size is the serialized index, not process memory (RSS); allocator overhead and Python objects are not included.
- **Single-threaded search.** Throughput is measured on one thread. Multi-threaded batch search scales differently for the two index types and is not part of the published run.
