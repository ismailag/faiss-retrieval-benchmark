# FAISS retrieval benchmark

**How much accuracy does approximate vector search give up, and what does it buy?** This project measures exact search (`IndexFlatIP`) against the two main approximate index families in [FAISS](https://github.com/facebookresearch/faiss), HNSW graph search (`IndexHNSWFlat`) and IVF inverted-file search (`IndexIVFFlat`). It sweeps the parameters of each on two datasets, the real GloVe-100 word vectors (1.18 million, the standard hard case of [ann-benchmarks](https://github.com/erikbern/ann-benchmarks)) and seeded synthetic clusters, and publishes every number with its recall, its run-to-run range, the hardware, and the command that regenerates it.

- **Reproducible:** a public dataset pinned by its SHA-256 and seeded synthetic data, fixed thread counts, 5 alternating runs per case, one command rebuilds every number and chart below.
- **Honest numbers:** recall@10 against exact ground truth next to every speed number; medians with min–max ranges; validity checks on every timed search.
- **Explained:** each headline names what limits it (distance computations per query), not only how fast it is.
- **Interactive:** a web app with two pages. **Your data** connects a Qdrant collection or an S3 Vectors index, copies it to your computer, and takes questions: it shows the texts that exact search finds next to those a fast index (HNSW or IVF) loses, lets you change the search settings or measures the best ones, and draws the vectors on a 2-D or 3-D t-SNE map, with a view of how much of each neighborhood the map keeps. **Learn** has the same views on made-up points and on public data, and a dashboard of the measured results. Every search in it is a real FAISS search.

<p align="center">
  <img alt="The 3-D playground: exact search and HNSW search side by side on 3,000 seeded points. The view rotates; the query moves with the arrow keys and recall@10 rises from 0.00 to 1.00" src="docs/playground-3d.gif" width="900">
</p>

The 3-D playground with its default, deliberately weak HNSW graph (`M` 3, `efConstruction` 8, `efSearch` 10) on 3,000 seeded points. At the starting query, HNSW misses all 10 true neighbors (coral rings) and returns other points (amber diamonds). Each arrow-key move of the query runs a new search, and recall@10 climbs back to 1.00 inside a dense cluster.

## Results

The published results, with their charts, the methods and the limits, are in [docs/benchmarks.md](docs/benchmarks.md).

## Quick start

Requirements: Python 3.12 or later, [uv](https://docs.astral.sh/uv/), Node.js 20.19 or later, and a CPU. No GPU and no paid services. The synthetic data is generated; GloVe-100 is downloaded once (485 MB) and needs about 3 GB of free memory to benchmark.

Run the web app:

```bash
uv sync --locked                                  # Python dependencies (pinned)
(cd frontend && npm ci && npm run build)          # build the web app once
uv run vecbench serve                             # then open http://127.0.0.1:8000
```

Tests and benchmark:

```bash
uv run pytest                                                 # run the test suite
uv run vecbench bench --preset smoke --out /tmp/smoke.json    # quick sanity run, a few seconds
uv run vecbench data import ann-benchmarks --dataset glove-100-angular   # once: download, check, store
uv run vecbench bench --published --report                    # the published runs (see "Results")
uv run vecbench projection bench --published                  # the playground map's projection benchmark (about 1 hour)
```

For frontend development, run `uv run vecbench serve` and, in a second terminal, `cd frontend && npm run dev`; Vite serves the app on `http://localhost:5173` and forwards `/api` to the API.

`data import` downloads `glove-100-angular.hdf5`, rejects it unless its size and SHA-256 match the pinned values, checks FAISS exact search against the neighbors the file publishes, and stores the vectors in `data/` (git-ignored). `bench --published --report` runs the `glove-100` preset (about 5 hours on the reference laptop; keep the machine awake and otherwise idle) and the synthetic `full` preset (about 15 minutes), writes `results/glove-100.json` and `results/benchmark.json`, the charts in `docs/charts/glove-100/` and `docs/charts/`, and each README block between its own results markers. `uv run vecbench report` redraws every chart and block from the existing result files. `bench --preset smoke --dataset NAME` runs a preset's sweeps on any stored dataset.

## Import your own vectors

Any stored dataset runs through the same benchmark: `uv run vecbench bench --preset smoke --dataset NAME` runs the smoke sweeps on it, `--preset full` the full ones.

| Source | Command | Needs |
|---|---|---|
| Local file | `uv run vecbench data import file vectors.npy --name mine` | A `.npy` file with one 2-D array, or an `.hdf5` file in the ann-benchmarks layout |
| Amazon S3 Vectors | `uv run vecbench data import s3vectors --bucket B --index I --region R --name mine` | The `s3vectors` extra (`uv sync --extra s3vectors`), AWS credentials with `s3vectors:GetIndex`, `ListVectors` and `GetVectors`; `--profile P` picks an AWS profile |
| Qdrant | `uv run vecbench data import qdrant --url http://localhost:6333 --collection C --name mine` | The `qdrant` extra (`uv sync --extra qdrant`); `QDRANT_API_KEY` if the server needs a key |

To keep the text behind the vectors, name the field that holds it: `--text-field body` for a Qdrant payload field, `--text-key body` for an S3 Vectors metadata key. The import then stores that text and the point id or key of every vector in `data/mine/text.jsonl`, and the playground shows them. No other field is stored, and without the option none is read. The text never enters a benchmark result, and the vectors keep the same SHA-256 with or without it. A stored dataset is never changed, so to add text to one, import it again under a new name.

S3 Vectors and Qdrant are data sources only: their vectors are read once and searched offline with FAISS; their own search is not timed. A source without its own query set (a `.npy` file, S3 Vectors, Qdrant) gets a seeded random sample of its vectors held out as queries (`--n-queries`, default 1,000 but at most a fifth of the vectors; `--seed`), and those vectors leave the base. Vectors are sorted by key or point id first, so the same content always gives the same stored dataset and SHA-256. Credentials come from the usual places (boto3's chain, `QDRANT_API_KEY`) and are never stored. Stored datasets live in `data/` (git-ignored); a result names the dataset and the kind of source, never a bucket, index, URL or path.

### New vectors from the text, with BGE-M3

A dataset stored with text can get new vectors from [BGE-M3](https://huggingface.co/BAAI/bge-m3), a multilingual text embedding model that runs here on the CPU:

```bash
uv sync --extra rag                                             # onnxruntime and tokenizers
uv run vecbench data embed --from mine --name mine-bge          # downloads the model once, 586 MB
```

The new dataset holds one 1,024-d vector per text and keeps the texts, their source ids and the same held-out queries; `mine` does not change. The model is the int8 ONNX version from [Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3) (MIT), pinned to one commit by size and SHA-256 and kept in `data/.models/`. Only the model is quantized; the vectors are float32. A text longer than 512 tokens is cut, and the command says how many were. Vectors without text are left out. Each text is embedded on its own, never in a padded batch, so its vector does not depend on the other texts. The texts stay on this machine: ONNX Runtime would send usage data to Microsoft by default, and vecbench turns that off before it loads.

### Questions to your own vectors

A question can be compared only with vectors of the model that made them, and a database does not tell which model that was. So the model is checked once:

```bash
uv run vecbench model check --dataset mine                      # was it BGE-M3? (extra: rag)
uv run vecbench model check --dataset mine \
  --url https://llm.example/v1 --model my-embedding-model     # or your own; its key in QUESTION_MODEL_API_KEY
```

The check embeds up to 20 of the stored texts again and compares the vectors with the stored ones: at least 90% of the texts must have their own vector as the nearest one, and the median cosine similarity must be at least 0.85 ([why](docs/methodology.md#imported-datasets-not-published)). Vectors that BGE-M3 made elsewhere can so take questions without new vectors. A model that fails is not used, and the command says what the numbers were and the most likely reason. The result counts only for these vectors.

Your own model needs an OpenAI-style `/embeddings` address, such as a gateway or a local model server. **The checked texts and every later question are sent to that address**; the search itself stays on this computer, and the page names the address before you ask. The key is read from `QUESTION_MODEL_API_KEY` or typed in a request, and is never written. If something stood in front of each text when its vector was made, give it with `--text-prefix`; if the model wants something in front of each question, with `--question-prefix`, which the check cannot test. Not supported: vectors shortened with the `dimensions` option of an API, and models without such an address.

### Which index for your data?

```bash
uv run vecbench advise --dataset mine                                   # measures, then advises
uv run vecbench advise --result results/glove-100.json --target-recall 0.9   # reads a result, runs nothing
```

`advise` runs the benchmark protocol on all vectors of a stored dataset, with HNSW and IVF settings sized to their number, and gives two answers with the measured numbers behind them. The **best fast index** is the HNSW or IVF setting with the lowest median p50 latency among those that reach the recall target (default 0.95). Settings whose latency ranges overlap with it count as equally fast; among them the smallest index wins, then the shortest build. The **best index overall** is exact search while its p50 latency is at most 10 ms, because it misses nothing; above that it is the best fast index, if one reaches the target and is measurably faster. For the GloVe-100 result above and recall 0.95 it names the setting the results name, HNSW `M` 32, `efConstruction` 200, `efSearch` 512; for recall 0.9 it names IVF with 4,096 cells and `nprobe` 128, because its latency range overlaps with that of the fastest HNSW setting and its index is smaller. A run takes about a minute for a few thousand vectors and hours for a million. The result stays in `data/.advice/`, where the playground reads it. The advice holds for the machine it ran on and for the dataset's own queries. The recall is an average over them: one query can lose more, most of all when no vector is close to it, and only exact search never loses one. See [the rules](docs/methodology.md#index-advice).

## Architecture

```mermaid
flowchart LR
    subgraph engine["Python package: vecbench"]
        datasets["datasets.py<br/>seeded clustered vectors"]
        sources["sources.py<br/>imports: public datasets, files"]
        databases["databases.py<br/>imports: S3 Vectors, Qdrant"]
        embed["embed.py<br/>BGE-M3: text to vectors"]
        question["question_model.py<br/>checks and asks BGE-M3<br/>or your own model"]
        store["store.py<br/>checksummed stored datasets"]
        search["search.py<br/>FAISS indexes, validated search"]
        metrics["metrics.py<br/>recall@k, percentiles"]
        bench["bench.py<br/>presets, benchmark runner"]
        results["results.py<br/>result file format,<br/>published results"]
        report["report.py, charts.py, text.py<br/>README block, SVG charts"]
        advice["advice.py<br/>best index at a recall target"]
        retrieval["retrieval.py<br/>indexes over a whole<br/>stored dataset"]
        playground["playground.py<br/>exact vs HNSW or IVF,<br/>2-D/3-D or t-SNE map"]
        projection["projection.py, projection_quality.py,<br/>projection_bench.py<br/>t-SNE, UMAP, PCA maps, map quality"]
        api["api.py, data_api.py<br/>FastAPI"]
        jobs["jobs.py<br/>one vecbench command<br/>at a time"]
        cli["cli.py<br/>vecbench command"]
        datasets --> bench & playground
        sources --> store --> bench
        sources --> databases --> store
        sources --> embed <--> store
        embed & retrieval --> question --> playground & api
        search & metrics --> sources & results & bench & playground
        results --> bench & report & api & advice
        advice --> report & api
        store --> playground & projection & retrieval
        search --> retrieval --> playground
        projection --> playground
        playground --> api
        databases --> api
        jobs --> api
        jobs -- "starts" --> cli
        cli --> bench & report & advice & sources & databases & embed & question & api & projection
    end
    data[("data/<br/>stored datasets, git-ignored")]
    result[("results/*.json")]
    web["frontend/<br/>React + ECharts + three.js:<br/>your data, learn"]
    store <--> data
    bench -- "vecbench bench" --> result
    projection -- "vecbench projection bench" --> result
    result --> report
    result -- read --> api
    data -- "read (playground)" --> api
    api -- "/api + built web app" --> web
```

The benchmarks run only as a command, in their own process, and are the only writers of the result files; the API and the report only read them. `vecbench advise` runs the same benchmark and keeps its result next to the data, in `data/.advice/`. The server can start such commands for the web app (an import, `vecbench advise`, `vecbench model check` and `vecbench data embed`): one at a time, each in its own process, which gives its memory back at the end and can be stopped. A benchmark never reads the network: a public dataset is downloaded and checked once by `vecbench data import`, and every run checks the stored files against their SHA-256. A playground request on synthetic points builds its own indexes from a seed, so such requests share nothing. Between requests the API keeps the embedding model, loaded with the first question, the exact index and the last 2 fast indexes of the stored dataset in use, the SHA-256 of each stored dataset's files, recomputed when a file's device, inode, modification time or size changes, and up to 4 fitted t-SNE maps with the neighborhoods measured on them, each keyed by its dataset's SHA-256, sample and map dimension. A stored dataset is never changed, only written once or removed. The frontend's request and response types are generated from the API's OpenAPI schema, and CI fails if they drift apart.

## API

`uv run vecbench serve` starts the API on `http://127.0.0.1:8000` (FastAPI's interactive docs at `/docs` load Swagger UI from a public CDN). It is a local, single-user demo: there is no authentication, and it listens on localhost unless you pass `--host`. The endpoints that look at a source, start or stop a job, or remove a dataset work only while it listens on this computer, and refuse a request that another website's page sends. The same holds for a question to your own model. A key in such a request goes to the job through its environment; it is never written to disk, logged or returned. The key of your own model also stays in the server's memory until it ends, because every question needs it.

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Status, FAISS and NumPy versions, FAISS threads per request |
| `GET /api/playground/config` | Default values and limits for every playground parameter, one set for synthetic points and one for stored datasets |
| `GET /api/playground/points` | The seeded 2-D or 3-D points of a playground dataset (`dim`, default 2) |
| `POST /api/playground/search` | One query (2 or 3 coordinates, matching `dim`), searched with exact (`IndexFlatL2`) and HNSW (`hnsw`) or IVF (`ivf`) indexes on the same points: both neighbor lists with their scores (Euclidean distances), matched, missed and incorrect ids, recall, timing; for IVF also the cells, the scanned cells and any empty result slots |
| `GET /api/playground/datasets` | The stored datasets in the data folder: name, dimension, vector and query counts, how many vectors a search reads, the HNSW settings of a Qdrant source, whether they are public, whether they hold text, and the model for questions to them with the address it is sent to (never their source) |
| `GET /api/playground/stored/{name}/points` | A seeded sample of a stored dataset (`seed`, `n_points`) on a 2-D or 3-D t-SNE map (`dim`), with the map's quality at k 5, 10, 20 and 50 (neighborhood recall, trustworthiness, continuity; over up to 1,000 of the sample's vectors), the dataset row of each dot, and how many vectors the dataset holds and a search reads |
| `GET /api/playground/stored/{name}/preservation` | For the same map (same parameters): how many of every vector's k nearest neighbors are also among its k nearest dots, for every k up to 200 (less than half of a smaller sample), the mean recall at each k, and each dot's 15 nearest dots; the two tables are base64 bytes |
| `GET /api/playground/stored/{name}/neighborhood` | One sampled vector (`row`) on the same map: its nearest vectors and its nearest dots, each with its rank in the other space and its cosine similarity |
| `POST /api/playground/stored/{name}/search` | From a spot picked on the map (`query`, map coordinates; the server builds its full vector from the dots nearest to it) or from a typed `question` (embedded with the dataset's checked model; `embed_ms` is the time it took), exactly one of them. It searches all vectors of the dataset (`n_searched`: up to 100,000), in their full dimension with cosine similarity: exact (`IndexFlatIP`) and HNSW or IVF, same response as `POST /api/playground/search`, ids are dataset rows, scores are cosine similarities, and `positions` gives the place of every result on the map, also of one without a dot; IVF cell centers are on the map; `map_recall` is the share of the exact top k that are among the k dots nearest the spot, or null when the map does not draw every searched vector; `passages` holds the text of every result when the dataset has text |
| `POST /api/sources/qdrant/inspect` | What a Qdrant server (`url`, `api_key`) holds: its collections, or for one `collection` the number of points, the vectors with their HNSW settings, and the names of the payload fields with text |
| `POST /api/sources/s3vectors/inspect` | The same for Amazon S3 Vectors (`region`, `profile`): the vector buckets, the indexes of one `bucket`, or for one `index` its dimension and the metadata keys with text |
| `POST /api/jobs` | Starts an import (`import_qdrant`, `import_s3vectors`), the index advice (`advise`), the check of a question model (`check_model`) or new BGE-M3 vectors (`embed`) as a `vecbench` command and answers at once; 409 while another job runs |
| `GET /api/jobs` | The last jobs, so that a reloaded page finds the one that runs |
| `GET`, `DELETE /api/jobs/{id}` | How far a job is, then its summary or why it failed; `DELETE` stops it, and a stopped import leaves nothing behind |
| `PUT /api/datasets/{name}/model-key` | Takes the key (`api_key`) of the dataset's question model again after a restart; it is kept in memory only |
| `DELETE /api/datasets/{name}` | Deletes a stored dataset, its advice and its question model, never the source it came from |
| `GET /api/playground/stored/{name}/advice` | The last `vecbench advise` run on this dataset: the best fast index at `target_recall` (default 0.95) and the best index overall, with their reasons; 404 before the first run |
| `GET /api/benchmarks` | The published results (GloVe-100, synthetic) and whether each is available |
| `GET /api/benchmarks/{name}` | One published result, validated; only published names are served |

The made-up points on the **Learn** page are searched in **2-D or 3-D with Euclidean distance**, so that "near on screen" means "near in the search". It is for intuition only: in 2-D and 3-D, HNSW misses mostly with small `M` and `efConstruction`, while at 100 or 128 dimensions the same index misses far more often (see "Results"). Both views share one set of defaults, so switching from 2-D to 3-D shows what one more dimension does: with the default graph, recall@10 drops from about 0.72 to 0.56 (a probe over 200 random queries). Both dimensions are drawn with three.js, which loads the first time a page draws points. Exact and approximate search sit side by side with one camera (or one each, with "Sync cameras" off): in 3-D drag to rotate, in 2-D drag to pan, scroll to zoom, drag the query itself to move it (searched on release), click a point (3-D) or any spot (2-D) to search from there, and hover any point for its id, rank and distance. The coordinates are the vectors themselves, not a projection, so the search sphere (a circle in 2-D) is exact: it reaches the k-th true neighbor, every true neighbor lies within it and every approximate-only result on or outside it. Correct matches are mint discs, missed neighbors coral rings, approximate-only results amber diamonds; the legend hides any of them. While a newer request runs, the result on screen dims. IVF misses are easy to see: the points of the `nprobe` scanned cells are brighter, and a true neighbor just across the border of a cell that was not scanned is lost; raising `nprobe` scans more cells. With small cells, some result slots stay empty, and each counts as a miss. Each IVF cell needs at least 39 points (FAISS k-means asks for them), which caps `nlist`. Each request builds its own indexes on one FAISS thread; limits on every parameter keep a request under about half a second on the reference laptop.

**Connect your data.** The **Your data** page lists the datasets on this computer. **Connect data** asks for the address of Qdrant and its key, or for an AWS region and profile, lists the collections or indexes, and copies the one you choose with the text field you choose. It suggests a name, says how much disk a Qdrant copy takes, and warns when the database compares vectors by another distance than cosine, or when a key would go over `http://` to another computer. The copy runs as a `vecbench` command in its own process (see "Import your own vectors" for the same commands); a bar on every page shows its progress and stops it, and a reloaded page finds it again. The database is only read. A public dataset, such as GloVe-100, is under **Learn**.

**One dataset, one page.** From top to bottom: the question, the texts found and lost, the search settings, the index advice, the map, and the numbers of the search, folded. Every search reads all of its real vectors, also those that the import held out as queries, in their full dimension with cosine similarity, as the benchmark searches them. Above 100,000 vectors it reads one seeded sample of 100,000, and the page says so: the other vectors are never found. The settings of each dataset start at normal values (`M` 16, `efConstruction` 100, `efSearch` 100, or 64 cells and `nprobe` 8), not at the weak ones of the synthetic points; a Qdrant collection starts with its own `m` and `ef_construct`, which the import keeps. `efSearch` and `nprobe` work at once; `M`, `efConstruction` and `nlist` need a new index, so they wait for the **Rebuild the index** button. Only the picture is 2-D or 3-D: a [t-SNE](https://opentsne.readthedocs.io/) map of a seeded, normalized sample of up to 10,000 vectors (the "Dots on the map" slider) (openTSNE, perplexity 30, or less for fewer than 91 vectors, cosine, PCA initialization, Barnes-Hut, the sample's seed, 4 threads), which places vectors that are near in full dimension near each other where it can. Vectors of 64 or 100 dimensions do not fit into 2 or 3 without loss, so the legend states what the map keeps and what it shows: how many of the dataset's vectors a search reads and how many the map draws (100,000 and 3,000 of GloVe-100's 1,183,514 by default), the neighborhood recall@10 (the share of a vector's 10 nearest neighbors in full dimension that are also among its 10 nearest dots), trustworthiness@10 (low when dots near on the map are far in truth) and continuity@10 (low when true neighbors are drawn far away), and, when the map draws every searched vector, how many of a search's exact results are among the dots nearest the spot. A result without a dot is marked about where the map would put it. Retrieval recall (HNSW or IVF against exact search) and map recall are separate numbers: the map never takes part in a search. `vecbench projection bench --published` compares t-SNE, UMAP and PCA on 3,000 GloVe-100 vectors, 2-D and 3-D, 5 runs each ([result](results/projection-glove-3k.json), [method and full findings](docs/methodology.md#projection-benchmark-the-playgrounds-map)). t-SNE with perplexity 30 kept the most neighbors: recall@10 0.259 in 2-D and 0.282 in 3-D, trustworthiness@10 0.839 and 0.867. The best UMAP setting kept 0.204 and 0.238, and had the higher continuity; PCA kept 0.019 and 0.026. Perplexity 15 to 50 and 750 instead of 500 iterations gave no measurable gain at k = 10, so the playground keeps its setting. openTSNE was chosen over scikit-learn because it can place new points on a fitted map, which the IVF cell centers need. On a t-SNE map the distance between groups of dots means little, and nearness is a hint, not the search: a true neighbor can sit far from the query, and there is no search circle. The query is any spot you pick on the map (a click anywhere in 2-D, a click on a dot in 3-D, or a drag or the arrow keys in both), and it stays where you picked it. A map spot has no exact full vector, so the server builds one: the average of the vectors of the 5 dots nearest to the spot, each weighted by exp(−2 d²/d_k²), where d is its distance to the spot and d_k that of the farthest of the 5. It is a guess at what lies there, not a real vector; the search from it is exact. A probe on GloVe-100 measured how good the guess is: 200 of its held-out queries were placed on the map with openTSNE's `transform`, a vector was built at each place, and its 10 nearest neighbors were compared with the real query's. Over three samples, in 2-D and 3-D, the built vector shared 26–29%, 23–28% and 23–25% of them with 1,000, 3,000 and 10,000 vectors. Averaging 1, 10, 15, 20 or 30 dots shared less in most cases; 5 was chosen on two of the samples and checked on the third. On the UMAP map used before, the best rule shared only about 10% with 10,000 vectors, and the nearest dot alone or UMAP's own `inverse_transform` shared less. Hover texts and the table show cosine similarities, higher is closer. A map of 3,000 vectors takes about 10 to 40 s, and a map of 10,000 vectors 44 s in 2-D and 94 s in 3-D (one probe each on an i7-1265U); it is then kept in memory, so searches on it do not wait for it. openTSNE is imported only when a map is drawn, so a benchmark run never loads it. Only the drawn and the searched rows are read from disk, so memory stops growing at 100,000 vectors: at 1,024 dimensions, with one HNSW index, the search took 1.3 GB. The first search on that many vectors took 36 s, of which the HNSW build took 31 s (`M` 16, `efConstruction` 100, up to 8 threads; the highest settings take minutes). On 100,000 GloVe-100 vectors it took 10 s, and the next one with another `efSearch` 0.02 to 1 s, because the index and the places on the map are kept. All are single probes on the same laptop. Up to 10,000 vectors the index is built on one thread, so the same settings always give the same graph; above that, two builds can differ slightly. The first request after the server starts also checks the dataset's SHA-256, which reads the whole file once. `vecbench serve --data-dir DIR` points the playground at another data folder.

**Ask a question.** The question field is the first thing on the page of a dataset. It works when the model that made the vectors is known. If it is not, and the dataset has text, the page asks for it: BGE-M3 on this computer, or your own model with its address, its name and its key, or "I do not know", which makes a second dataset with new BGE-M3 vectors. The first two run `vecbench model check` (see "Questions to your own vectors"). Without text the field is off. A question asked before the map is drawn waits for it. The model that made the dataset's vectors embeds the question, and the search uses that vector, so it is not a guess like a spot's. The question also lands on the map, about where its vector lies: openTSNE places it among the fitted dots, and the search does not use that place. The question stays when you change the sample, the index or the dimension; a click or a drag on the map goes back to searching from a spot. With BGE-M3, the first question takes longer, because the server checks and loads the 586 MB model: about 5 s when the file is in the disk cache, and up to 40 s when it is not; in one probe on the reference laptop, on about 3,000 vectors, later questions took 0.5 to 0.8 s, of which 45 to 77 ms made the vector, and the server used 1.3 GB of memory. With BGE-M3 the question goes only to your own server; with your own model it also goes to that model's address, and the page names that address first. The server does not store or log it. The key of your own model stays in the memory of the server, so after a restart the page asks for it again when a question fails.

**Texts found and texts lost.** Recall says how many results an approximate search lost, not what they were. For a dataset with text, a panel starts with one sentence (how many texts were lost, and the rank of the best one), lists the texts exact search found with the lost ones marked, and lists the texts that took their places. It is right under the question, or under the map for a spot you clicked. A weak HNSW graph can lose the best text for a question while it still returns ten texts, and nothing in its answer says so; raise `M`, `efConstruction` or `efSearch` and the text comes back. When BGE-M3 finds no text close to the question (best cosine similarity below 0.5), the page says that the texts may hold no answer: exact search still returns its ten nearest texts, their scores are close together, an approximate search loses more of them, and the loss costs little. The limit is a hint chosen in a probe, not a rule.

**Index advice.** The button **Find the best settings** runs `vecbench advise` on the dataset. Then a card names the best index overall and the best fast index for a recall of 0.90, 0.95 or 0.99, and one button sets the search to the fast one. That button is off when the setting is outside the limits of the page.

**Map quality.** The switch above the map changes from Search to Map quality: one full-width view of the t-SNE map that shows where the map can be trusted. Each dot's color is its vector's neighborhood recall@K, the share of its K nearest neighbors in full dimension (cosine) that are also among its K nearest dots. Both searches are exact, run over the same sampled vectors and leave the vector itself out. The scale is always 0 to 100%, from violet (poor) through blue and cyan to mint (excellent), for every K and every map, so colors can be compared; most of a GloVe-100 map is violet and blue because the map loses most neighbors. Above the scale, a histogram shows how many vectors have each recall. The K slider goes from 1 to 200, along the map's mean recall and the recall of a random map, K / (N − 1), which grows with K; play visits each step in turn. The dots never move: only the colors change. "Smooth colors" averages each color over the dot and its 15 nearest dots to show regions; every number stays raw. Click a dot to inspect it: preserved neighbors (near in both spaces, thin white rings), displaced neighbors (true neighbors drawn farther away, coral rings) and false neighbors (near on the map only, amber diamonds), each with its true rank, map rank and similarity. Vectors are named by their dataset row, as in a search result. For a dataset imported with its text, the inspector also shows the vector's text and source id, and the start of each neighbor's text; the stored GloVe-100 file holds no words. The view uses the map that is already drawn; measuring it adds about 0.4 s for 3,000 vectors and 3.5 s for 10,000 (one probe each, i7-1265U). See [the definitions and limits](docs/methodology.md#neighborhood-recall-per-vector-the-map-quality-view).

## Known limitations

- GloVe-100 is 2014 word vectors, not the sentence embeddings most retrieval systems use today; synthetic data with isotropic noise is different again. Compare the shapes of the trade-offs more than the absolute recall values.
- One GloVe-100 run takes about 5 hours, mostly HNSW builds on one thread.
- One laptop CPU under WSL2, with mixed performance and efficiency cores that cannot be pinned; the min–max ranges show the resulting noise.
- Single-query latency includes the Python call into FAISS, which matters most for the fastest HNSW and IVF settings.
- Index size is the serialized index, not process memory.
- The playground's map of a stored dataset keeps about a quarter of each vector's 10 nearest neighbors among its 10 nearest dots (0.259 for 3,000 GloVe-100 vectors in 2-D, 0.282 in 3-D); no measured setting of t-SNE, UMAP or PCA kept measurably more. The legend shows the values for each map.

## Project layout

```text
src/vecbench/
  datasets.py   seeded clustered vectors
  sources.py    imports: pinned public datasets and local files
  databases.py  imports: Amazon S3 Vectors and Qdrant (optional extras)
  embed.py      text to vectors with BGE-M3 on ONNX Runtime (optional extra)
  question_model.py the model for typed questions: BGE-M3 or your own, checked against the stored vectors
  store.py      stored datasets: checksummed .npy files with a manifest
  search.py     metric handling, index builders, validated search
  metrics.py    recall@k, latency percentiles, run summaries
  bench.py      benchmark presets and runner
  environment.py the machine, software and git state a run records
  results.py    result file format and the published results
  advice.py     the best index and parameters for a recall target, from a result
  report.py     the README results block
  charts.py     the SVG charts of a result
  text.py       labels and number formats all three use
  retrieval.py  the exact and fast indexes over a whole stored dataset, kept in memory
  playground.py exact versus HNSW or IVF for one query: 2-D/3-D points, or a stored dataset on a t-SNE map
  projection.py t-SNE, UMAP and PCA maps behind one interface
  projection_quality.py neighborhood recall, trustworthiness and continuity of a map, and the recall of each vector
  projection_bench.py the projection benchmark: presets, runner, result file
  api.py        FastAPI app: playground and benchmark endpoints, which only read
  data_api.py   endpoints that look at a source, start and stop a job, take a model key, or remove a dataset
  jobs.py       long work for the web app: one vecbench command at a time, in its own process
  cli.py        vecbench bench | advise | report | serve | openapi | data import | data embed | model check | projection bench | projection report
frontend/       React + TypeScript web app (Vite, ECharts, three.js); src/api-schema.gen.ts is generated
stubs/          type declarations for h5py, boto3, botocore, onnxruntime, openTSNE and umap-learn, whose own are missing or incomplete
tests/          pytest suite (small synthetic data, fixed seeds, no timing assertions)
results/        published benchmark results (JSON)
data/           imported datasets (git-ignored)
docs/           methodology and generated charts
```

## License

[MIT](LICENSE).
