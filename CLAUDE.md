# CLAUDE.md

Engineering rules for this repository. They apply to every contributor, human or AI agent.

## Project

A benchmark and visualization demo for vector retrieval with FAISS. It measures how index types and their parameters trade recall against search latency, throughput, build time and memory, and it shows the results as charts.

This is a public portfolio project. Every committed file is public.

## Status

The first build is Tier 3 and was approved as a plan with a design note. It lands in three PRs: the benchmark engine (`src/vecbench/`), a FastAPI backend, and a React and TypeScript web app.

Decisions settled in the approved plan:

- Python 3.12 or later, uv, `uv.lock`. Frontend: npm, `package-lock.json`.
- Data: seeded synthetic vectors (`vecbench.datasets`) and stored datasets imported once into `data/` (`vecbench.store`, git-ignored). Public data comes only from a pinned URL with a pinned size and SHA-256 (`vecbench.sources.ANN_BENCHMARKS`; GloVe-100 from ann-benchmarks). The benchmark checks the stored SHA-256 and never reads the network. Imports from local files, Amazon S3 Vectors and Qdrant (optional extras `s3vectors`, `qdrant`) are data sources; Qdrant is also the target of the live test. Their own search is never timed. Added after the first build.
- Embeddings: BGE-M3 int8 on ONNX Runtime (`vecbench.embed`, optional extra `rag`), a public file pinned by URL, size and SHA-256 and kept in `data/.models/`. One text per model call; ONNX Runtime's usage data stays off. Tests use a tiny model (`tests/tiny_model.py`), never a download. Added after the first build.
- Typed questions: only on a dataset whose model is known (`vecbench.question_model`): BGE-M3 when `data embed` made the vectors, else a model that passed `vecbench model check` for these vectors (recorded in `data/.question-models/`). That model is BGE-M3 or the user's own behind an OpenAI-style address, to which the checked texts and every question then go; the page says so. Such a question is taken only while the server listens on this computer, and only from its own page. A question is never logged or stored; the user's key stays in memory. Tests use `tests/fake_model.py`, never a real service. Added after the first build.
- Indexes: `IndexFlatIP` (exact, ground truth), `IndexHNSWFlat` and `IndexIVFFlat`, cosine similarity. Sweeps: `M`, `efConstruction` and `efSearch` for HNSW; `nlist` and `nprobe` for IVF (presets in `vecbench.bench.PRESETS`). IVF was added after the first build.
- Playground on a stored dataset: a search reads every vector (`vecbench.retrieval`: up to 100,000, else a seeded sample, and the page says so), also the held-out queries. The map draws a sample; ids are dataset rows. The benchmark and `advise` do not use this module. Added after the first build.
- Index advice: `vecbench advise` runs the benchmark with `bench.sweep_for` and reads the answer from its result with `advice.advise`, a pure function; the API reads `data/.advice/` and can start the command as a job. Unpublished: it describes one dataset on one machine. Added after the first build.
- Connecting data: the API can look at a Qdrant server or S3 Vectors (`vecbench.databases`: names and sizes, never a text) and runs imports, advice, model checks and new vectors as `vecbench` commands (`vecbench.jobs`: one at a time, own process). These routes and the removal of a dataset are in `vecbench.data_api`; they work only while the server listens on this computer, and only for its own page. A key comes from the environment or a request, goes to the job by its environment, and is never written, logged or returned. Tests use `tests/fake_qdrant.py`, never a real service. Added after the first build.
- Live test (`vecbench.live`): after a click, one search goes to the Qdrant collection behind a copy, as an app sends it and with `exact: true`, which gives the right answer. The address comes from the manifest, never from a request. Read only, never timed, same rules for keys and for who may ask as the data routes. Added after the first build.
- Relevance of the found chunks (`vecbench.relevance`): optional, off at first, for a typed question only. Once the user turns it on, the question and the chunks of both searches go to a hosted reranker (BGE Reranker Base on Cloudflare Workers AI, behind the `Reranker` interface) with the user's account; the page says so first. The number is a prediction, shown next to the cosine similarity. It changes no ranking, no recall and no time, and no published number uses it. A chunk is not sent twice for the same question. Scores and account stay in memory, with the rules for keys and for who may ask as the data routes. Tests use `tests/fake_reranker.py`, never the real service. Reranking inside the search is another feature. Added after the first build.
- Web app: three pages with addresses of their own. **Explore** (list, connect, one page per dataset, a workspace that fills the window: search, the numbers of the query and the map in the main part; one panel next to it with the settings over the retrieved chunks; expert settings closed until opened; no part for what cannot be used), **Benchmark** (the published results) and **Learn** (made-up points, public datasets). The map starts as one projection, colored by how well it keeps neighbors, with the search on it; Compare shows exact and approximate search side by side. Long work is a job, shown by one bar on every page. The colors of the dots and marks are frozen (`scene` in `theme.ts`, pinned by a test), on the same neutral ground as the page. The speedup of one query is shown when the usual time of one search lies outside every repeat of the other; published numbers keep the rule below. Added after the first build.
- Visualization: web app (FastAPI and React). The published results are in `docs/benchmarks.md`; its numbers and SVG charts are generated by `vecbench report`. The README is for people who connect their own data and holds no benchmark number; `docs/guide.md` describes the app and the commands in detail, `docs/development.md` the architecture, the API and the project layout.
- CI: GitHub Actions, read-only permissions, actions pinned by commit SHA, no secrets.
- License: MIT.

## Workflow

- **Classify first.** Tier 0: read-only. Tier 1: 1 or 2 files, no risk. Tier 2: a feature or fix inside existing modules. Tier 3: a new module or package, a breaking change, or more than about 8 files. When unsure, pick the higher tier.
- **Route.** Tier 3: plan, design, human approval, build, review, ship. Tier 1 and 2: build, review, ship, with the goal, the definition of done and the test list in the PR description.
- **Evidence, not confidence.** A claim names the command, the commit and the observed output. Verdicts are VERIFIED, NOT VERIFIED or INCONCLUSIVE. Inconclusive is not a pass.
- **Honest gates.** Never skip or delete a test, loosen an assertion, raise a tolerance, add `# noqa` or `# type: ignore`, or bypass CI to get green, unless a person approves it by name in the PR.
- **Only what the task needs.** No abstraction with one caller. No cleanup outside the code you touch.
- **Root causes.** Reproduce a defect first, then fix the first wrong decision in the code.

## Approval boundaries

- Allowed: read, search, run tests, linters and benchmarks locally, edit files on a feature branch.
- Ask first: commit, push, open or comment on a PR or issue.
- Explicit approval for each action: merge to `main`, force-push or history rewrite, a release, changes to repository settings, secrets or Actions permissions, deleting published results, installing tools, hooks, plugins or MCP servers.

## Benchmark rules

The published numbers are the product. Each one must be reproducible and explained.

- Report recall@k against exact ground truth (brute-force search, for example `IndexFlatL2`) with every latency or throughput number. State the recall definition. A speed number without its recall is not a result.
- Compare index types along parameter sweeps (for example `nprobe`, `efSearch`), not single hand-picked settings. Tune every compared index the same way.
- Time training, adding and searching separately. Report memory separately.
- Fix random seeds. Set and record the thread count.
- Record the environment with each result: CPU model, core count, OS, Python, FAISS and NumPy versions, thread count, dataset, dimension, vector count, query count, k, warm or cold cache.
- Run each case at least 5 times, alternate the cases, and report the median and the range. A gap smaller than the range is "no measurable difference".
- Confirm the timed region did the work: result shapes, no unexpected `-1` ids, the expected query count.
- Name the limiter behind each headline claim. A surprising number is a lead to investigate, not a result.
- Each chart shows the dataset, the hardware and the run-to-run variation. Axes have units.
- One documented command regenerates every published result and chart.

## Tests

- pytest. Test observable behavior: return values, raised errors, files written, CLI output.
- See each new test fail for the right reason before it passes.
- Test retrieval code on small synthetic data with fixed seeds, against brute-force results.
- Never assert on wall-clock time in tests. Speed belongs to the benchmark harness.
- Zero tests collected is a failure. Read the summary line, not only the exit code.

## Public repository hygiene

- No secrets, tokens, personal data, employer or client data, or local machine paths in committed files.
- Synthetic data is generated by a seeded script. A public dataset is downloaded by script from a pinned URL, checked against a pinned SHA-256 before it is parsed, and its source URL and license are recorded in the code and in every result. A result never names a private source (bucket, index, host). Never commit raw datasets, built indexes or large binaries.
- Each new dependency is justified, maintained, license-compatible and pinned in the lock file. Run a vulnerability scan (for example `pip-audit`) when you add one.
- Stage files by name. Never `git add -A` or `git add .`.
- One logical change per commit. `main` changes only through reviewed PRs.

## Commands

Local gate, run before every push:

```bash
uv sync --locked
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest
uv run pip-audit          # after any dependency change
(cd frontend && npm ci && npm run typecheck && npm test && npm run build && npm run check:api-types)
(cd frontend && npm audit)   # after any npm dependency change
```

After any change to an API schema, regenerate the frontend types with `(cd frontend && npm run gen:api)` and commit `frontend/src/api-schema.gen.ts`.

Benchmark:

```bash
uv run vecbench data import ann-benchmarks --dataset glove-100-angular   # once: download, check, store
uv run vecbench bench --preset smoke --out /tmp/smoke.json   # sanity run, a few seconds
uv run vecbench bench --published --report                   # regenerates every published result and chart
uv run vecbench advise --dataset NAME                        # best index for a stored dataset, not published
uv run vecbench projection bench --published                 # regenerates the playground map's projection result
```

App (local only, listens on 127.0.0.1):

```bash
./start.sh                             # for users: install, build the web app if it changed, serve, open
uv run vecbench serve                  # http://127.0.0.1:8000
uv run vecbench openapi --out /tmp/openapi.json
```

Run the full benchmark on a committed, clean tree (the result records the commit and whether tracked files had changes) and on a quiet machine.
