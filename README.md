# vecbench: test the search behind your RAG

A RAG system answers from the texts that its vector search finds. A fast index can lose the best text, and nothing in its answer says so. vecbench shows you what your search finds and what it loses, on your own data.

1. **Connect** a [Qdrant](https://qdrant.tech/) collection or an [Amazon S3 Vectors](https://aws.amazon.com/s3/features/vectors/) index in the browser. vecbench copies it to your computer. Your database is only read.
2. **Ask** a question, and read the texts that an exact search finds next to those that a fast index (HNSW or IVF) loses.
3. **Change** the search settings and see the lost texts come back, or let vecbench measure the best settings for you.
4. **Look** at your vectors on a 2-D or 3-D map, and see where the map can be trusted.

It runs on your computer, for one person. There is no login, and no cloud service unless you turn one on.

<p align="center">
  <img alt="A question is typed on the page of a dataset. The HNSW index loses four of the ten best texts. Relevance is turned on, and the page says that HNSW missed the most relevant chunk. Sorted by relevance, this lost chunk is at the top of the list. The efSearch slider moves up, and the chunk comes back, in the end with all ten best texts." src="docs/search.gif" width="900">
</p>

Made-up help-center texts, with an index that is weak on purpose (`M` 8, `efConstruction` 16, `efSearch` 10): it loses 4 of the 10 best texts, and one of them holds the answer. With a higher `efSearch` all of them come back. The lost texts are measured. The relevance numbers are made up: for the film, a stand-in on the same computer took the place of the model at Cloudflare.

## Start

You need Linux, macOS or WSL on Windows, [uv](https://docs.astral.sh/uv/getting-started/installation/), and [Node.js](https://nodejs.org/en/download) 20.19 or later (22.12 or later in version 22). No GPU.

```bash
git clone https://github.com/ismailag/faiss-retrieval-benchmark.git
cd faiss-retrieval-benchmark
./start.sh
```

The first start downloads the packages and builds the page. Then the page opens at `http://127.0.0.1:8000`. Press Ctrl+C in the terminal to stop it, and run `./start.sh` again after a `git pull`. If another program uses that port, choose one: `./start.sh --port 8001`.

## Connect your data

Click **Connect data** and fill in the form.

| Your data is in | You need |
|---|---|
| Qdrant | The address, for example `http://localhost:6333`, and an API key that may read, if your server asks for one |
| Amazon S3 Vectors | A region, and an AWS login on this computer that may use `s3vectors:ListVectorBuckets`, `ListIndexes`, `GetIndex`, `ListVectors` and `GetVectors`; you can name an AWS profile |

Then choose the collection or index, and the field that holds the text. **Without that field you get the map and the settings, but no questions and no texts.** A bar shows the progress and can stop the copy.

The copy is a snapshot. When your database changes, connect it again under a new name, and remove the old copy with its **Remove** button.

## Ask questions

A question can be compared only with vectors of the model that made them. So vecbench asks you once which model that was, and tests it on up to 20 of your texts:

| Your vectors come from | Choose | Where your texts and questions go |
|---|---|---|
| BGE-M3 | **BGE-M3**: a 586 MB download, once | Nowhere: the model runs on your computer |
| Another model | **Another model**: its OpenAI-style address, its name and its key | To that address. The page names it first |
| You do not know | **I do not know**: makes a second copy with new BGE-M3 vectors | Nowhere |

New BGE-M3 vectors let you ask, but you then test that model, not the vectors that your RAG uses.

## Read the result

- **Retrieved chunks** compares the fast index with an exact search, which looks at every vector and never loses one. If the exact search does not find the right text either, no index setting helps: look at the texts, how they are cut, or the model.
- **Settings** start at the values of your Qdrant collection, or at usual ones. `efSearch` and `nprobe` work at once. Under **Advanced settings**, `M`, `efConstruction` and `nlist` need **Rebuild the index**.
- **Find the best settings** measures many settings with your own vectors and names the best index. For a small collection that is often exact search: it is fast enough, and it loses nothing.
- **Relevance** says if a lost chunk mattered. It is off until you turn it on. Then a model at Cloudflare reads your question with each found chunk and predicts how relevant the chunk is, and the page marks the relevant ones that the fast index lost. You need a [Cloudflare account](docs/guide.md#relevance-of-the-chunks); the free one is enough to try it.

- **The numbers** under the search field are for this one query: recall, latency, speedup and, for IVF, the scanned vectors.

The middle of the page shows one view at a time:

- **Projection** draws your data as dots, with your question and its chunks on it. The color of a dot says how much of its neighborhood the map keeps. Click a dot to see what it is, or to search from it. The search itself never uses the map.
- **Compare** shows the exact and the fast search side by side.
- **Query details** holds the ranks and the scores of the search.
- **Live database**, for a copy of a Qdrant collection, has a button that repeats the same search in your Qdrant and shows which texts Qdrant itself missed. Everything else runs on the copy.

More detail, and the same steps as commands, are in the [guide](docs/guide.md).

## What stays private

- The copy stays in the folder `data/` on your computer, which git ignores.
- Your questions and texts leave your computer in two cases only: when you choose your own model, to its address, and while **Relevance** is on, to Cloudflare. The page says so before you start.
- The live test sends the vector of your search to your own Qdrant, not its words, and only after a click. It reads and never writes.
- Keys are not written to disk or to a log. After a restart you type them again, or set `QDRANT_API_KEY`, `QUESTION_MODEL_API_KEY`, and `CLOUDFLARE_ACCOUNT_ID` with `CLOUDFLARE_API_TOKEN` before you start.
- The server listens only on your computer. A website that you visit cannot read, copy or remove your data through it.

## Limits

- It searches a **copy with FAISS**. Only the live test asks your real database: Qdrant with cosine or dot distance, one search at a time, not S3 Vectors yet. It tests the vector search alone, without the filters, hybrid search or reranker of your app, and it does not measure speed.
- Above 100,000 vectors, a search reads a seeded sample of 100,000, and the page says so.
- **Relevance** is a prediction, not the truth. Its model was made for English and Chinese, and of a long chunk it reads only the start.
- The text must be in a top-level field.
- Not supported for questions: models without an OpenAI-style address, such as Amazon Bedrock models without a gateway, and vectors that were shortened with a `dimensions` option.
- The automatic tests use stand-ins for Qdrant, Amazon S3 Vectors, Cloudflare and model services, not the real ones. They run on Linux; macOS is not tested.

## The benchmark

vecbench is also a benchmark of FAISS index types. It measures how HNSW and IVF trade recall for speed on GloVe-100 (1.18 million word vectors) and on synthetic data, with every number next to its recall, its range over 5 runs, the hardware, and the command that repeats it.

<a href="docs/benchmarks.md">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/charts/glove-100/recall_latency-dark.svg">
    <img alt="GloVe-100: recall@10 against p50 latency for each HNSW and IVF build and for exact search" src="docs/charts/glove-100/recall_latency-light.svg">
  </picture>
</a>

- [Results](docs/benchmarks.md): the numbers, what limits each index, and what each parameter does
- [Method](docs/methodology.md): data, protocol, definitions and limits
- [Guide](docs/guide.md): the app in detail, and the commands
- [Development](docs/development.md): architecture, API, tests

## License

[MIT](LICENSE).
