# Development

How vecbench is built, and how to work on it. The rules for changes are in [CLAUDE.md](../CLAUDE.md).

## Set up and test

Requirements: [uv](https://docs.astral.sh/uv/), which installs Python 3.12 or later, and Node.js 20.19 or later (22.12 or later in version 22).

```bash
uv sync --locked                                  # Python packages, with the developer tools
uv run pytest                                     # the test suite
(cd frontend && npm ci && npm test && npm run build)   # the web app
uv run vecbench serve                             # then open http://127.0.0.1:8000
```

For frontend development, run `uv run vecbench serve` and, in a second terminal, `cd frontend && npm run dev`; Vite serves the app on `http://localhost:5173` and forwards `/api` to the API. The tests use stand-ins for Qdrant, Amazon S3 Vectors, Cloudflare and model services, never the real ones.

## Architecture

```mermaid
flowchart LR
    subgraph engine["Python package: vecbench"]
        datasets["datasets.py<br/>seeded clustered vectors"]
        sources["sources.py<br/>imports: public datasets, files"]
        databases["databases.py<br/>imports: S3 Vectors, Qdrant"]
        live["live.py<br/>live test on the source of a copy"]
        embed["embed.py<br/>BGE-M3: text to vectors"]
        question["question_model.py<br/>checks and asks BGE-M3<br/>or your own model"]
        relevance["relevance.py<br/>rates chunks against a question<br/>with a hosted reranker"]
        post["web.py<br/>one request to a web model"]
        store["store.py<br/>checksummed stored datasets"]
        search["search.py<br/>FAISS indexes, validated search"]
        metrics["metrics.py<br/>recall@k, percentiles"]
        bench["bench.py<br/>presets, benchmark runner"]
        results["results.py<br/>result file format,<br/>published results"]
        report["report.py, charts.py, text.py<br/>docs/benchmarks.md, SVG charts"]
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
        post --> question & relevance
        relevance --> api
        search & metrics --> sources & results & bench & playground
        results --> bench & report & api & advice
        advice --> report & api
        store --> playground & projection & retrieval
        search --> retrieval --> playground
        projection --> playground
        playground --> api
        databases --> live --> api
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

The benchmarks run only as a command, in their own process, and are the only writers of the result files; the API and the report only read them. `vecbench advise` runs the same benchmark and keeps its result next to the data, in `data/.advice/`. The server can start such commands for the web app (an import, `vecbench advise`, `vecbench model check` and `vecbench data embed`): one at a time, each in its own process, which gives its memory back at the end and can be stopped. A benchmark never reads the network: a public dataset is downloaded and checked once by `vecbench data import`, and every run checks the stored files against their SHA-256. A playground request on synthetic points builds its own indexes from a seed, so such requests share nothing. Between requests the API keeps the embedding model, loaded with the first question, the exact index and the last 2 fast indexes of the stored dataset in use, the SHA-256 of each stored dataset's files, recomputed when a file's device, inode, modification time or size changes, up to 4 fitted t-SNE maps with the neighborhoods measured on them, each keyed by its dataset's SHA-256, sample and map dimension, and the last 20,000 relevance scores, each keyed by a hash of the model, the question and the text. A stored dataset is never changed, only written once or removed. The frontend's request and response types are generated from the API's OpenAPI schema, and CI fails if they drift apart.

## API

`uv run vecbench serve` starts the API on `http://127.0.0.1:8000` (FastAPI's interactive docs at `/docs` load Swagger UI from a public CDN). It is a local, single-user demo: there is no authentication, and it listens on localhost unless you pass `--host`. The endpoints that look at a source, start or stop a job, or remove a dataset work only while it listens on this computer, and refuse a request that another website's page sends. The same holds for a question to your own model, for a live search in your own database and for the relevance of chunks. A key in such a request goes to the job through its environment; it is never written to disk, logged or returned. The keys of your own model and of your Qdrant, and your Cloudflare account, also stay in the server's memory until it ends, because every question, every live search and every rating needs them.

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
| `POST /api/playground/stored/{name}/search` | From a spot picked on the map (`query`, map coordinates; the server builds its full vector from the dots nearest to it) or from a typed `question` (embedded with the dataset's checked model; `embed_ms` is the time it took), exactly one of them. A spot needs its map (`dataset`); a question does not, and without it the answer comes without waiting for the map: `query` and the IVF cell centers are empty, `positions` and `map_recall` null. It searches all vectors of the dataset (`n_searched`: up to 100,000), in their full dimension with cosine similarity: exact (`IndexFlatIP`) and HNSW or IVF, same response as `POST /api/playground/search`, ids are dataset rows, scores are cosine similarities, and `positions` gives the place of every result on the map, also of one without a dot; IVF cell centers are on the map; `map_recall` is the share of the exact top k that are among the k dots nearest the spot, or null when the map does not draw every searched vector; `passages` holds the text of every result when the dataset has text |
| `POST /api/playground/stored/{name}/live-search` | The same start (`query` or `question`), sent to the Qdrant collection that the copy came from, as an app searches (`hnsw_ef` optional) and exactly: the right texts, which of them the server lost, what it gave instead, and how many vectors are in its HNSW index; read only and not timed |
| `POST /api/playground/stored/{name}/relevance` | The predicted relevance, from 0 to 1, of the chunks in `rows` (1 to 100 dataset rows) to a `question`, null for one without text, and in `n_sent` how many of them were sent to the provider: the others were rated for this question before. Apart from the search, which never waits for it; 409 without an account, 502 when the provider gives no usable answer |
| `GET /api/relevance` | Which model rates the chunks, where they are sent, and whether the server knows an account |
| `PUT /api/relevance/account` | Takes the Cloudflare account (`account_id`, `api_token`); it is kept in memory only |
| `POST /api/sources/qdrant/inspect` | What a Qdrant server (`url`, `api_key`) holds: its collections, or for one `collection` the number of points, the vectors with their HNSW settings, and the names of the payload fields with text |
| `POST /api/sources/s3vectors/inspect` | The same for Amazon S3 Vectors (`region`, `profile`): the vector buckets, the indexes of one `bucket`, or for one `index` its dimension and the metadata keys with text |
| `POST /api/jobs` | Starts an import (`import_qdrant`, `import_s3vectors`), the index advice (`advise`), the check of a question model (`check_model`) or new BGE-M3 vectors (`embed`) as a `vecbench` command and answers at once; 409 while another job runs |
| `GET /api/jobs` | The last jobs, so that a reloaded page finds the one that runs |
| `GET`, `DELETE /api/jobs/{id}` | How far a job is, then its summary or why it failed; `DELETE` stops it, and a stopped import leaves nothing behind |
| `PUT /api/datasets/{name}/model-key` | Takes the key (`api_key`) of the dataset's question model again after a restart; it is kept in memory only |
| `PUT /api/datasets/{name}/source-key` | Takes the key (`api_key`) of the Qdrant server behind a copy again after a restart; it is kept in memory only |
| `DELETE /api/datasets/{name}` | Deletes a stored dataset, its advice and its question model, never the source it came from |
| `GET /api/playground/stored/{name}/advice` | The last `vecbench advise` run on this dataset: the best fast index at `target_recall` (default 0.95) and the best index overall, with their reasons; 404 before the first run |
| `GET /api/benchmarks` | The published results (GloVe-100, synthetic) and whether each is available |
| `GET /api/benchmarks/{name}` | One published result, validated; only published names are served |

## Project layout

```text
src/vecbench/
  datasets.py   seeded clustered vectors
  sources.py    imports: pinned public datasets and local files
  databases.py  imports: Amazon S3 Vectors and Qdrant (optional extras); one search in Qdrant
  embed.py      text to vectors with BGE-M3 on ONNX Runtime (optional extra)
  question_model.py the model for typed questions: BGE-M3 or your own, checked against the stored vectors
  relevance.py  how relevant a chunk is to a question, as a hosted reranker predicts it
  web.py        one request with a key to a model on the web
  store.py      stored datasets: checksummed .npy files with a manifest
  search.py     metric handling, index builders, validated search
  metrics.py    recall@k, latency percentiles, run summaries
  bench.py      benchmark presets and runner
  environment.py the machine, software and git state a run records
  results.py    result file format and the published results
  live.py       the live test: what the source of a copy itself loses
  advice.py     the best index and parameters for a recall target, from a result
  report.py     the results blocks of docs/benchmarks.md
  charts.py     the SVG charts of a result
  text.py       labels and number formats all three use
  retrieval.py  the exact and fast indexes over a whole stored dataset, kept in memory
  playground.py exact versus HNSW or IVF for one query: 2-D/3-D points, or a stored dataset on a t-SNE map
  projection.py t-SNE, UMAP and PCA maps behind one interface
  projection_quality.py neighborhood recall, trustworthiness and continuity of a map, and the recall of each vector
  projection_bench.py the projection benchmark: presets, runner, result file
  api.py        FastAPI app: playground and benchmark endpoints, which only read
  data_api.py   endpoints that look at a source, start and stop a job, take a key or an account, or remove a dataset
  jobs.py       long work for the web app: one vecbench command at a time, in its own process
  cli.py        vecbench bench | advise | report | serve | openapi | data import | data embed | model check | projection bench | projection report
frontend/       React + TypeScript web app (Vite, ECharts, three.js); src/api-schema.gen.ts is generated
stubs/          type declarations for h5py, boto3, botocore, onnxruntime, openTSNE and umap-learn, whose own are missing or incomplete
tests/          pytest suite (small synthetic data, fixed seeds, no timing assertions)
results/        published benchmark results (JSON)
data/           imported datasets (git-ignored)
docs/           guide, results with generated charts, methodology, this page
start.sh        installs, builds and opens the app
```
