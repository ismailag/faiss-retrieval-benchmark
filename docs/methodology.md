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

`vecbench data import` also stores vectors from a local file, an Amazon S3 Vectors index or a Qdrant collection, and `vecbench bench --dataset NAME` runs any preset's sweeps on them. These sources have no query set, so a seeded random sample of their vectors is held out as queries and removed from the base; the manifest records the seed. Vectors are sorted by key or point id before the split, so the same content gives the same stored dataset. The services are read once; their own search is never timed. A result names only the dataset and the kind of source. A Qdrant or S3 Vectors import can keep each vector's text (`--text-field`, `--text-key`) in a separate file with its own SHA-256; the benchmark never reads it.

`vecbench data embed` makes a new stored dataset from the text of another one with BGE-M3 (int8 ONNX, pinned by SHA-256; the vector of the first token, scaled to unit length; texts cut at 512 tokens). It keeps the split into base and held-out queries, so the held-out queries are passages, not questions. A question typed in the playground is embedded the same way, with no instruction in front of it. The manifest records the model, the SHA-256 of its file and how many texts were cut.

`vecbench model check` tests whether a model made the vectors of a stored dataset, because a database does not tell. It embeds up to 20 stored texts again (a seeded sample) and compares each new vector with the stored ones. The model passes when at least 90% of the texts have their own vector as the nearest one and the median cosine similarity between new and stored vector is at least 0.85. The limit comes from one probe (BGE-M3 int8, 20 of 150 docstrings of the Python standard library): the median was 1.00 for the same text, 0.94 to 0.98 with a prefix or a title in front or in lower case, 0.89 for the first half of the text, 0.72 for the same model with another pooling (the mean of all tokens), and 0.00 for unrelated vectors. With the other pooling every text still found its own vector, so the similarity limit is needed too. A model that passes is not proven to be the same one, only close enough on these texts. How close the int8 version is to vectors of the full BGE-M3 has not been measured.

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
- Ties: a query whose exact k-th and (k+1)-th scores differ by at most 1e-6 has an ambiguous k-th neighbor, and an approximate search that returns the other one is counted as a miss. Every result records how many queries have such a tie (`tied_queries`); the results page states it when it is not zero.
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
- The results in [benchmarks.md](benchmarks.md), the charts and `results/benchmark.json` are all generated by the same command. No number is typed by hand.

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

## Index advice

`vecbench advise --dataset NAME` runs the protocol above (5 alternating runs, one build thread, single-query latency on one thread, k = 10) on every vector of a stored dataset, and reads the advice from the result. It is not published: it describes one dataset on one machine.

- **Sweep** ([`bench.sweep_for`](../src/vecbench/bench.py)): HNSW with the four builds of the published presets (`M` 16 and 32, `efConstruction` 40 and 200) and `efSearch` 10 to 512. IVF with L and L / 4 cells, where L is the largest power of 2 that is at most 4·√n and leaves 39 vectors per cell (n vectors), and `nprobe` in powers of 2 up to L / 4. For the published sizes this gives the published cells.
- **Best fast index** ([`advice.advise`](../src/vecbench/advice.py)): of all HNSW and IVF cases whose median recall@10 reaches the target, the one with the lowest median p50 latency. Cases whose p50 range over the runs overlaps with its range are not measurably slower; among all of these the smallest index wins, then the shortest median build time.
- **Best overall**: exact search if its median p50 is at most 10 ms, if no fast index reaches the target, or if the best fast index is not measurably faster. Else the best fast index. The 10 ms limit is a choice, not a measurement: making a question's vector with BGE-M3 on the same CPU takes about 45 ms, so a faster search would not change what a user notices.
- **Limits**: a setting outside the sweep can be better. The queries are the dataset's own, for an import without a query set vectors held out from it, so for text they are passages, not questions. The recall is a mean over the queries: single queries fall below it, most of all queries with no close vector, such as a question the texts do not answer. With few queries, a recall close to the target can fall on either side of it.

## Predicted relevance of chunks

The **Relevance** part of the web app rates the chunks of one typed question. It is not a benchmark, and no published number uses it. The code is in [`relevance.py`](../src/vecbench/relevance.py).

- **Model.** BGE Reranker Base (`@cf/baai/bge-reranker-base`) on Cloudflare Workers AI, a cross-encoder: it reads the question and one chunk together and gives one score.
- **Chunks.** Those that exact or approximate search returned for the question, each once. A chunk without text is not rated.
- **Scale.** The number is the score as Cloudflare gives it, from 0 to 1. Its docs do not give the range. A test with made-up texts on 2027-01-02 showed it: 0.96 for the text that answers the question, and less than 0.01 for the others. The makers' own raw score has no fixed range.
- **Checks.** An answer counts only with exactly one score from 0 to 1 for each text. Else the page shows no number at all.
- **Long chunks.** The model reads only the start. In the same test, the answer alone got 0.96, the answer with more than 1,200 other words after it 0.98, and with the same words before it 0.00. The makers' example cuts question and chunk together at 512 tokens.
- **Words.** The page calls a chunk relevant from 0.50 on, the middle of the scale: a choice, not a measured limit. Every sentence uses the numbers as shown, with two digits, and a tie is no loss. Relevant chunks can lie close together: in a test with real requests, all ten chunks of one question got 0.96 to 0.99. So a small gap between two of them is no finding: the sentence about a lost chunk is a warning only when the approximate search returned no relevant one, and the page speaks of the order by cosine only when a chunk that is not relevant comes first.
- **Apart from the search.** The rating is a request of its own, after the answer of the search. It changes no ranking, no recall and no time. Recall still compares with exact search, never with this number.

Limits: one model's prediction is not a judgment by people, and how good it is on your texts, or in languages other than English and Chinese, was not measured here. "The most relevant chunk" is the best of the found ones, not of the whole dataset.

## Projection benchmark (the playground's map)

`uv run vecbench projection bench --published` measures how much of each vector's neighborhood a 2-D or 3-D map of a stored dataset keeps. The map is only the playground's picture: every search runs on the vectors, in their full dimension, never on the map. The code is in [`projection.py`](../src/vecbench/projection.py), [`projection_quality.py`](../src/vecbench/projection_quality.py) and [`projection_bench.py`](../src/vecbench/projection_bench.py); the result is `results/projection-glove-3k.json`, and `vecbench projection report FILE` prints it as a table. The definitions below are also stored in the result file.

### Population

- One seeded random sample of 3,000 GloVe-100 database vectors (seed 7, the playground's default sample), L2-normalized. The stored dataset's SHA-256 is checked first.
- Every configuration maps the same 3,000 rows, and every row is a query (Q = N = 3,000).
- The map shows 3,000 of 1,183,514 vectors (0.25%). The playground draws the same sample. Its searches read up to 100,000 vectors, so a result can lie outside the sample; it is then placed on the finished map, which this benchmark does not measure.

### Metrics

Ground truth is exact FAISS search, separate from the HNSW and IVF indexes under test: `IndexFlatIP` (cosine) on the normalized vectors, `IndexFlatL2` (Euclidean) on the map. For each query, only its own row is left out of both searches. A rank is a row's place among the N − 1 other rows, nearest first, starting at 1.

- **Neighborhood recall@k** = mean over queries of |N_vectors(q, k) ∩ N_map(q, k)| / k: the share of a vector's k true neighbors that are also among its k nearest dots.
- **Trustworthiness@k** (Venna and Kaski, 2001) = 1 − 2 / (Q k (2N − 3k − 1)) × the sum, over each query's k nearest dots that are not among its k true neighbors, of (their rank in the vectors' space − k). It is 1 when no dot near on the map is far in truth.
- **Continuity@k**: the same with the two spaces swapped. It is 1 when no true neighbor is drawn far away.
- k ∈ {5, 10, 20, 50}. The normalization holds for k < N / 2.
- Ranks are computed for a batch of queries at a time under a 64 MB cap, never as an N × N matrix. A probe on 2,000 GloVe-100 rows with a PCA map matched `sklearn.manifold.trustworthiness` to 5 decimals at every k, for trustworthiness and for continuity (scikit-learn's function with the spaces swapped).

### Configurations

| Method | Settings | Sweep |
|---|---|---|
| PCA | eigenvectors of the covariance matrix, signs fixed | none |
| t-SNE (openTSNE 1.0.4) | cosine, PCA initialization, learning rate auto (N / 12), Barnes-Hut, 4 threads, 250 iterations of early exaggeration, then `n_iter` | perplexity ∈ {5, 10, 15, 30, 50} with `n_iter` 750 (1,000 iterations in all), plus the playground's setting before this benchmark: perplexity 30, `n_iter` 500 |
| UMAP (umap-learn 0.6.1) | cosine, `compatibility_layout=True` (the classic 0.5.x pipeline; 0.6 warns that its default will change), other settings default, 1 thread (a seed makes umap-learn single-threaded) | `n_neighbors` ∈ {5, 10, 15, 30, 50} × `min_dist` ∈ {0.0, 0.1, 0.3} |

Every configuration runs in 2-D and in 3-D, each fitted on its own.

### Protocol

1. Sample and normalize once; write the sample to a temporary file.
2. Run 5 rounds, one per projection seed (7, 11, 23, 31, 47). Each round runs every configuration once, always in the same order, so the configurations alternate.
3. Each run is a fresh process. `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMBA_NUM_THREADS` are set to the projection's thread count. The process loads the sample, fits an untimed warm-up map on its first 200 rows (imports, numba compilation), then:
   - **Fit time:** wall time of the fit on all 3,000 rows.
   - **Peak memory:** the process's peak RSS during the fit minus its RSS just before the fit. The peak mark is reset (`/proc/self/clear_refs`) after the warm-up, so imports, numba compilation and the warm-up fit are not counted.
   - **Quality:** measured after the fit, and timed separately.
4. A failed run is recorded with its error, and the command exits non-zero. A failed run has no measurements.

Each value is reported as the median over the 5 runs and its min–max range. For t-SNE and UMAP the range shows both seed-to-seed variation and timing noise. PCA has no randomness, so its quality has no range.

### Results

`vecbench projection bench --published` on commit `2f1bd0c` (clean tree), 21 December 2026: 44 configurations × 5 runs, 0 failed, 58 minutes on the reference laptop (Intel i7-1265U, WSL2; Python 3.12.3, FAISS 1.16.1, NumPy 2.5.5, openTSNE 1.0.4, umap-learn 0.6.1). The rows below are copied from `vecbench projection report results/projection-glove-3k.json`, which prints all 44; median (min to max) over 5 runs.

| Configuration | recall@10 | recall@50 | trust@10 | cont@10 | fit s | threads | peak MiB |
|---|---|---|---|---|---|---|---|
| pca 2-D | 0.019 (0.019 to 0.019) | 0.061 (0.061 to 0.061) | 0.626 (0.626 to 0.626) | 0.668 (0.668 to 0.668) | 0.01 (0.01 to 0.01) | 1 | 5 (5 to 5) |
| pca 3-D | 0.026 (0.026 to 0.026) | 0.077 (0.077 to 0.077) | 0.667 (0.667 to 0.667) | 0.727 (0.727 to 0.727) | 0.01 (0.01 to 0.01) | 1 | 5 (5 to 5) |
| tsne 2-D (perplexity 30, n_iter 500) | 0.259 (0.259 to 0.260) | 0.200 (0.198 to 0.201) | 0.839 (0.836 to 0.843) | 0.814 (0.805 to 0.815) | 9.27 (8.58 to 10.64) | 4 | 22 (22 to 23) |
| tsne 3-D (perplexity 30, n_iter 500) | 0.282 (0.281 to 0.283) | 0.220 (0.217 to 0.221) | 0.867 (0.862 to 0.868) | 0.837 (0.835 to 0.840) | 20.79 (19.33 to 22.02) | 4 | 24 (23 to 24) |
| tsne 2-D (perplexity 5, n_iter 750) | 0.242 (0.241 to 0.244) | 0.166 (0.164 to 0.170) | 0.820 (0.817 to 0.822) | 0.797 (0.788 to 0.799) | 10.24 (9.84 to 16.00) | 4 | 10 (10 to 10) |
| tsne 2-D (perplexity 30, n_iter 750) | 0.259 (0.259 to 0.261) | 0.200 (0.198 to 0.201) | 0.839 (0.836 to 0.843) | 0.814 (0.805 to 0.815) | 13.19 (10.74 to 15.14) | 4 | 22 (22 to 22) |
| tsne 2-D (perplexity 50, n_iter 750) | 0.259 (0.254 to 0.260) | 0.206 (0.206 to 0.207) | 0.848 (0.838 to 0.850) | 0.820 (0.814 to 0.824) | 12.59 (12.21 to 15.88) | 4 | 31 (31 to 33) |
| umap 2-D (n_neighbors 5, min_dist 0.0) | 0.204 (0.201 to 0.205) | 0.177 (0.174 to 0.179) | 0.793 (0.786 to 0.796) | 0.811 (0.803 to 0.811) | 4.37 (3.16 to 4.68) | 1 | 44 (44 to 44) |
| umap 3-D (n_neighbors 5, min_dist 0.0) | 0.238 (0.236 to 0.239) | 0.188 (0.187 to 0.189) | 0.823 (0.823 to 0.825) | 0.822 (0.820 to 0.823) | 4.03 (3.41 to 4.57) | 1 | 44 (44 to 45) |
| umap 2-D (n_neighbors 15, min_dist 0.1) | 0.150 (0.149 to 0.150) | 0.184 (0.184 to 0.186) | 0.770 (0.768 to 0.772) | 0.836 (0.832 to 0.836) | 5.36 (4.73 to 5.86) | 1 | 47 (47 to 47) |
| umap 2-D (n_neighbors 30, min_dist 0.3) | 0.102 (0.100 to 0.103) | 0.171 (0.168 to 0.172) | 0.744 (0.739 to 0.748) | 0.838 (0.838 to 0.839) | 6.79 (6.35 to 7.55) | 1 | 51 (51 to 51) |
| umap 3-D (n_neighbors 30, min_dist 0.3) | 0.160 (0.159 to 0.161) | 0.207 (0.205 to 0.208) | 0.796 (0.795 to 0.798) | 0.858 (0.857 to 0.859) | 7.07 (6.40 to 8.07) | 1 | 51 (51 to 51) |

What the full table shows:

- **t-SNE keeps the most neighbors.** At every k (5, 10, 20, 50) and in both dimensions, some t-SNE setting has a higher recall than every UMAP setting, by more than the ranges. Its trustworthiness@10 (0.82 to 0.87) is also above every UMAP setting (0.73 to 0.83).
- **UMAP has the higher continuity.** Its continuity@10 reaches 0.838 in 2-D and 0.858 in 3-D, against 0.820 and 0.844 for the best t-SNE setting. A large `min_dist` raises UMAP's continuity and lowers its recall: it draws fewer true neighbors very far away, but fewer of them among the nearest dots.
- **Perplexity matters little from 15 to 50.** In 2-D, recall@10 is 0.258, 0.259 and 0.259 for perplexity 15, 30 and 50, inside each other's ranges; 5 and 10 are lower. Perplexity 50 trades recall@5 (0.318 against 0.326) for recall@50 (0.206 against 0.200); its trustworthiness and continuity ranges overlap those of perplexity 30.
- **More iterations change nothing.** With perplexity 30, 750 iterations instead of 500 give the same quality within the ranges, and a longer fit (13.2 s against 9.3 s in 2-D).
- **3-D keeps more than 2-D** for every method: t-SNE recall@10 0.282 against 0.259.
- **UMAP fits faster.** 3 to 8 s on 1 thread, against 9 to 27 s for t-SNE on 4 threads. Three cases had one slow run each (up to 18.6 s against a 6.3 s median); quality is not timed and did not change.
- **PCA keeps almost nothing:** 2 to 3% at k = 10. A linear map cannot hold these neighborhoods.

**The playground keeps t-SNE with perplexity 30 and 500 iterations** (after 250 of early exaggeration). It has the highest or tied-highest recall@10 and trustworthiness@10 in 2-D and in 3-D, and the map exists to show a query's nearest results. Perplexity 50 has no measurable gain at k = 10, loses at k = 5 and needs more memory (31 against 22 MiB); 750 iterations gain nothing and fit longer. UMAP would fit faster and would draw fewer true neighbors far away, but its best setting keeps fewer of the 10 nearest: 0.204 against 0.259 in 2-D, 0.238 against 0.282 in 3-D.

**Limiter.** The loss comes from the dimension, not from the optimizer: more iterations, a perplexity from 15 to 50, and exact instead of approximate kNN inside openTSNE (a probe: 0.2592 against 0.2586) all move recall@10 by less than 0.01. The sample is also sparse: 3,000 random words of 1.18 million are rarely close to each other.

### Limitations

- One sample (3,000 vectors, seed 7) of one dataset. A sample this sparse holds few close words, so its 10 nearest neighbors are farther apart than in the full dataset. The playground draws exactly this kind of sample.
- t-SNE runs on 4 threads and UMAP on 1, each as the playground or a seeded fit would run it. Fit times compare those settings, not the algorithms at equal threads.
- Peak memory is the growth of the process during the fit: the fit's working memory, not the size of the map. It needs Linux (`/proc`); elsewhere it is not recorded.
- Only 3,000 vectors. The playground draws up to 10,000. A 10,000-vector run was not needed to choose (t-SNE led at every k by more than the ranges); whether the ranking holds there is not measured by this benchmark.

## Neighborhood recall per vector (the map quality view)

The **Projection** view of the web app colors a stored dataset's t-SNE map by the recall of each vector. It is a view of one map, not a published benchmark.

- **Measure.** For vector i of the N sampled vectors, recall@K(i) = |N_vectors(i, K) ∩ N_map(i, K)| / K, with the populations and metrics of the projection benchmark above: exact cosine search on the normalized vectors, exact Euclidean search on the map, the same N rows in both, row i left out of both. The mean over the vectors is the neighborhood recall@K defined above; the tests check that it equals `projection_quality.evaluate`.
- **Two means.** The line next to **Vector space** measures the first 1,000 sampled vectors, and the numbers under **Map quality** all of them, so the two can differ slightly (GloVe-100, 3,000 vectors, seed 7, 2-D: 0.256 and 0.261 at K = 10).
- **K** goes from 1 to 200, and stays below N / 2. A random map has an expected recall@K of K / (N − 1), so recall rises with K even without any structure; the timeline draws that line. It is 0.3% at K = 10 and 6.7% at K = 200 for 3,000 vectors.
- **Groups.** At K, a true neighbor is preserved when its rank on the map is at most K, and displaced otherwise; a false neighbor is among the K nearest dots with a true rank above K. There are always as many false neighbors as displaced ones.
- **Smoothing** averages the colors over a dot and its 15 nearest dots on the map. It changes no number, no histogram bar and no tooltip.

Limits:

- A true neighbor is a neighbor within the sample. 3,000 of 1,183,514 GloVe-100 vectors are sparse: in the full dataset, most of these neighborhoods would hold other vectors.
- Recall@K counts ranks, not distances: a neighbor drawn at rank K + 1 counts as lost, like one drawn across the map. The inspector shows the ranks. At small K the values are coarse: recall@1 is 0 or 1.
- Rows at equal distance have no true order. The counts and the inspector use the same lists, so they agree with each other.
- Dots can cover each other, and in 3-D far dots are drawn fainter. The hue still gives the score.
