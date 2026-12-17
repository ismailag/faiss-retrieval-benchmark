# Benchmark methodology

This page describes exactly what `uv run vecbench bench --published --report` measures and how. It runs two presets: `glove-100` (real word vectors) and `full` (synthetic clusters). The code is in [`src/vecbench/bench.py`](../src/vecbench/bench.py) and the result file format in [`src/vecbench/results.py`](../src/vecbench/results.py); the definitions below are also stored inside every result file (`definitions` in `results/benchmark.json`).

## Question

How much retrieval quality (recall@10) does approximate search with HNSW or IVF give up, and how much latency, throughput, build time and memory does it save, compared with exact search? The answer depends on the parameters of each index, so the benchmark sweeps them instead of picking one setting.

## Data

Vectors are always L2-normalized before indexing; similarity is the inner product (cosine similarity). Both datasets go through the same normalization (`search.prepare`).

### GloVe-100 (`glove-100` preset)

- **Source:** [`glove-100-angular.hdf5`](http://ann-benchmarks.com/glove-100-angular.hdf5) from [ann-benchmarks](https://github.com/erikbern/ann-benchmarks): 100-dimensional GloVe word vectors (Pennington, Socher and Manning, 2014), with a fixed split into 1,183,514 database vectors and 10,000 query vectors. The GloVe vectors are published under the [Open Data Commons PDDL 1.0](https://opendatacommons.org/licenses/pddl/1-0/) ([GloVe project page](https://nlp.stanford.edu/projects/glove/)).
- **Download and integrity:** `uv run vecbench data import ann-benchmarks --dataset glove-100-angular` downloads the file once (plain HTTP, 485,413,888 bytes) and checks its size and SHA-256 (`544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4`, pinned in [`sources.py`](../src/vecbench/sources.py)) before it parses it. A file with any other bytes is rejected.
- **Import check:** before storing, the import runs FAISS exact search (`IndexFlatIP` on normalized vectors) for the first 100 queries and compares its top 10 with the neighbors the file publishes. Below 0.99 agreement the import fails. The pinned file agrees on 1.0000.
- **Stored dataset:** the import writes `data/glove-100-angular/` (git-ignored): the vectors as float32 `.npy` files and a manifest with their origin and one SHA-256 over both files (`bb9910c1d3a4028088b2799cd5c78ec5429d2c555b5be84b10276fdd85109e2f`). The benchmark checks this hash before it starts and refuses any other data. The file has no zero vectors, no non-finite values and no duplicate database vectors.
- **Used:** all 1,183,514 database vectors, so the results are comparable with other benchmarks on this file, and 1,000 queries: a seeded random sample of the 10,000 (seed 0), never a prefix.
- The raw vectors have norms between 0.04 and 18.7; cosine similarity uses only their direction.

### Imported datasets (not published)

`vecbench data import` also stores vectors from a local file, an Amazon S3 Vectors index or a Qdrant collection, and `vecbench bench --dataset NAME` runs any preset's sweeps on them. These sources have no query set, so a seeded random sample of their vectors is held out as queries and removed from the base; the manifest records the seed. Vectors are sorted by key or point id before the split, so the same content gives the same stored dataset. The services are read once; their own search is never timed. A result names only the dataset and the kind of source.

### Synthetic clusters (`full` preset)

- `make_dataset` draws vectors from a seeded mixture of isotropic Gaussians ([`datasets.py`](../src/vecbench/datasets.py)).
- Cluster centers have an expected norm of about 1; each point adds Gaussian noise with an expected norm of about `spread`. `spread` therefore means the same at any dimension.
- Queries are fresh draws from the same mixture (separate random streams), never copies of database vectors.
- 100,000 database vectors, 1,000 queries, 128 dimensions, 64 clusters, `spread` 0.5, seed 0.

Why `spread` 0.5: in a probe on the full dataset, `spread` 0.25 and 0.5 gave nearly the same recall curve and 1.0 was slightly harder; 0.5 keeps the clusters clearly separated. The probe is not a published result.

## Indexes

| Index | FAISS class | GloVe-100 sweep | Synthetic sweep |
|---|---|---|---|
| Exact | `IndexFlatIP` | none | none |
| HNSW | `IndexHNSWFlat` (inner-product metric) | `M` ∈ {16, 32} × `efConstruction` ∈ {40, 200}; `efSearch` ∈ {10, 16, 32, 64, 128, 256, 512, 1024} | `M` ∈ {16, 32} × `efConstruction` ∈ {40, 200}; `efSearch` ∈ {10, 16, 32, 64, 128, 256, 512} |
| IVF | `IndexIVFFlat` (inner-product metric, exact `IndexFlatIP` coarse quantizer) | `nlist` ∈ {1024, 4096}; `nprobe` ∈ {1, 2, 4, …, 512} | `nlist` ∈ {256, 1024}; `nprobe` ∈ {1, 2, 4, 8, 16, 32, 64} |

Every HNSW build gets the same `efSearch` sweep and every IVF build the same `nprobe` sweep, so the builds of one family are compared on equal terms. Both search parameters are passed per search call (`SearchParametersHNSW`, `SearchParametersIVF`); the index object is never mutated between cases.

`efSearch` must be at least `k`: with FAISS 1.16.1, `efSearch` 1 and `k` 10 returned 195 missing ids (`-1`) for 200 queries in a probe, so the code rejects `efSearch < k`.

`nprobe` must be between 1 and the smallest `nlist`: FAISS silently scans all `nlist` lists for a larger `nprobe`, which would repeat a case under another name.

Why the GloVe-100 sweeps go further: in a probe on the full GloVe data (one run each, 1,000 queries, not a published result), the largest HNSW build (`M` 32, `efConstruction` 200) reached recall@10 0.984 only at `efSearch` 1,024, and the smallest (`M` 16, `efConstruction` 40) 0.885. IVF with `nlist` 1,024 reached 0.989 at `nprobe` 256, and with `nlist` 4,096 0.956. `nprobe` 512 shows where `nlist` 1,024 saturates.

Why the synthetic sweeps: in a probe on the synthetic dataset (one run, not a published result), `nlist` 256 reached recall@10 0.997 at `nprobe` 8 and 1.000 at 16; `nlist` 1024 reached 0.993 at 16 and 1.000 at 32. `nprobe` 1 to 64 therefore spans low recall to saturation for both builds. FAISS k-means asks for at least 39 training vectors per cell, so `nlist` 4,096 would need 159,744 vectors; the data has 100,000.

## Training

IVF is the only index here that needs training. `index.train` runs k-means on the base vectors themselves: spherical k-means for the inner-product metric, 10 iterations, FAISS's fixed seed 1234, on a seeded sample of at most 256 vectors per cell. On one thread, two trainings on the same data give the same centroids and the same search results (checked in a probe and in the test suite).

## Ground truth and recall

- Ground truth: one exact `IndexFlatIP` batch search over all database vectors. For GloVe-100, the import also checks this exact search against the neighbors published with the file (see "Data").
- recall@k = mean over queries of |approximate top-k ∩ exact top-k| / k. Ids are compared as sets; a missing id counts as a miss. k = 10.
- The exact index is also measured as a case; its recall must be 1.0 in every run.
- Ties: a query whose exact k-th and (k+1)-th scores differ by at most 1e-6 has an ambiguous k-th neighbor, and an approximate search that returns the other one is counted as a miss. Every result records how many queries have such a tie (`tied_queries`); the README states it when it is not zero.
- Empty result slots: IVF returns a missing id (`-1`) for every slot it cannot fill, when the `nprobe` probed lists hold fewer than k vectors in total. Each case records how many slots stayed empty in its batch search (`missing_ids`), and recall counts every empty slot as a miss.

## Protocol

1. Generate the synthetic data, or load the stored dataset after checking its SHA-256; take the configured samples; normalize once. The raw vectors are then released, so only the normalized copies stay in memory.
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

Each result stores what it ran on (`dataset`: description, source, size, and for a public dataset its URL, license and stored SHA-256; never the name of a private bucket, index or host), and: CPU model, logical CPU count, machine and OS string, Python, FAISS and NumPy versions, the default and the used thread counts, the `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` variables, load average at start and end, cache state (warm), git commit and whether tracked files had uncommitted changes, and start and finish times (UTC). It stores no host name and no file paths.

## Limitations

- **GloVe-100 is word vectors from 2014,** not the sentence embeddings most retrieval systems use today. It is the standard hard case of ann-benchmarks; modern embeddings often behave differently.
- **Run time and memory.** One run of the `glove-100` preset takes about 5 hours on the reference laptop, mostly the HNSW builds (one 20-minute build of `M` 32, `efConstruction` 200 per round). Its memory peaks at about 2.8 GB (measured) for a few minutes while the vectors are normalized, before anything is timed; the laptop's Linux environment (WSL2) has 7.6 GB. The laptop must not sleep during a run: a sleep inside a timed region would inflate that measurement.
- **Synthetic data.** The noise inside each cluster is isotropic, so the data has its full 128 intrinsic dimensions locally. Real text or image embeddings usually have lower intrinsic dimension and are easier for HNSW. Treat the absolute recall values as specific to this data; the shape of the trade-off is the transferable part.
- **One machine.** A laptop CPU (Intel i7-1265U, 2 performance and 8 efficiency cores) under WSL2. The operating system decides which core type runs the benchmark and cannot be pinned reliably from inside WSL2. Power mode and temperature also move the numbers; the min–max ranges show how much.
- **Python overhead in latency.** Single-query latency includes the Python call into FAISS and the result arrays it allocates. This overhead is the same for every case and matters most for the fastest HNSW and IVF settings.
- **Tail percentiles.** p99 over 1,000 queries rests on the slowest 10 queries of each run.
- **Memory.** Size is the serialized index, not process memory (RSS); allocator overhead and Python objects are not included.
- **Single-threaded search.** Throughput is measured on one thread. Multi-threaded batch search scales differently for the two index types and is not part of the published run.
