# Guide

What the app does in detail, and the commands behind it. To start, see the [README](../README.md).

- **The app:** [connect](#connect-your-data), [the page of a dataset](#the-page-of-a-dataset), [ask](#ask-a-question), [retrieved chunks](#retrieved-chunks), [relevance of the chunks](#relevance-of-the-chunks), [your real database](#your-real-database), [recommended settings](#recommended-settings), [map quality](#map-quality), [made-up points](#made-up-points)
- **The commands:** [import](#import-vectors-with-a-command), [new vectors](#new-vectors-from-the-text-with-bge-m3), [question model](#check-the-model-for-questions), [index advice](#which-index-for-your-data)

## Connect your data

**Explore** starts with the list of the datasets on this computer. **Connect data** asks for the address of Qdrant and its key, or for an AWS region and profile, lists the collections or indexes, and copies the one you choose with the text field you choose. It suggests a name, says how much disk a Qdrant copy takes, and warns when the database compares vectors by another distance than cosine, or when a key would go over `http://` to another computer. The copy runs as a `vecbench` command in its own process ([the same commands](#import-vectors-with-a-command)); a bar on every page shows its progress and stops it, and a reloaded page finds it again. The database is only read. On the page of a dataset, the list at the top changes to another one. A public dataset, such as GloVe-100, is under **Learn**, in **Public data**.

## The page of a dataset

The page fills the window. The main part holds the search field, the numbers of the query on screen, and the map; the panel next to it holds the settings over the retrieved chunks, which scroll on their own, so the map stays in sight. In a window narrower than 1,000 pixels, the panel stands under the map and the page scrolls.

The main part shows one view at a time:

- **Projection**, the first one: one map, colored by [how well it keeps the neighbors](#map-quality) of each vector, with your query and its found and missed chunks on it. A click on a dot shows what it is, and **Search from this dot** searches from there.
- **Compare**: exact and approximate search side by side on the same map. Here a click searches at once.
- **Query details**, a button next to the numbers of the query: all its numbers, and the ranks of both searches.
- **Live database**, for a copy of a Qdrant collection, after a question or a picked spot: [the same search in your real database](#your-real-database).

Every search reads all of its real vectors, also those that the import held out as queries, in their full dimension with cosine similarity, as the benchmark searches them. Above 100,000 vectors it reads one seeded sample of 100,000, and the page says so: the other vectors are never found.

The settings of each dataset start at normal values (`M` 16, `efConstruction` 100, `efSearch` 100, or 64 cells and `nprobe` 8), not at the weak ones of the synthetic points; a Qdrant collection starts with its own `m` and `ef_construct`, which the import keeps. `efSearch` and `nprobe` work at once; `M`, `efConstruction` and `nlist` need a new index, so they are under **Advanced settings** and wait for the **Rebuild the index** button.

Only the picture is 2-D or 3-D: a [t-SNE](https://opentsne.readthedocs.io/) map of a seeded, normalized sample of up to 10,000 vectors (the **Dots** slider of the map sample, under **Advanced settings**) (openTSNE, perplexity 30, or less for fewer than 91 vectors, cosine, PCA initialization, Barnes-Hut, the sample's seed, 4 threads), which places vectors that are near in full dimension near each other where it can.

Vectors of 64 or 100 dimensions do not fit into 2 or 3 without loss, so the line next to **Vector space** says how many neighbors the map keeps, and a click on it states what the map keeps and what it shows: how many of the dataset's vectors a search reads and how many the map draws (100,000 and 3,000 of GloVe-100's 1,183,514 by default), the neighborhood recall@10 (the share of a vector's 10 nearest neighbors in full dimension that are also among its 10 nearest dots), trustworthiness@10 (low when dots near on the map are far in truth) and continuity@10 (low when true neighbors are drawn far away), and, when the map draws every searched vector, how many of a search's exact results are among the dots nearest the spot. A result without a dot is marked about where the map would put it. Retrieval recall (HNSW or IVF against exact search) and map recall are separate numbers: the map never takes part in a search.

`vecbench projection bench --published` compares t-SNE, UMAP and PCA on 3,000 GloVe-100 vectors, 2-D and 3-D, 5 runs each ([result](../results/projection-glove-3k.json), [method and full findings](methodology.md#projection-benchmark-the-playgrounds-map)). t-SNE with perplexity 30 kept the most neighbors: recall@10 0.259 in 2-D and 0.282 in 3-D, trustworthiness@10 0.839 and 0.867. The best UMAP setting kept 0.204 and 0.238, and had the higher continuity; PCA kept 0.019 and 0.026. Perplexity 15 to 50 and 750 instead of 500 iterations gave no measurable gain at k = 10, so the playground keeps its setting. openTSNE was chosen over scikit-learn because it can place new points on a fitted map, which the IVF cell centers need.

On a t-SNE map the distance between groups of dots means little, and nearness is a hint, not the search: a true neighbor can sit far from the query, and there is no search circle.

Without a question, the query is a spot on the map. In **Compare** it is any spot you pick (a click anywhere in 2-D, a click on a dot in 3-D, or a drag or the arrow keys in both), and it stays where you picked it; in **Projection** it is a dot, by **Search from this dot**. A map spot has no exact full vector, so the server builds one: the average of the vectors of the 5 dots nearest to the spot, each weighted by exp(−2 d²/d_k²), where d is its distance to the spot and d_k that of the farthest of the 5. It is a guess at what lies there, not a real vector; the search from it is exact.

A probe on GloVe-100 measured how good the guess is: 200 of its held-out queries were placed on the map with openTSNE's `transform`, a vector was built at each place, and its 10 nearest neighbors were compared with the real query's. Over three samples, in 2-D and 3-D, the built vector shared 26–29%, 23–28% and 23–25% of them with 1,000, 3,000 and 10,000 vectors. Averaging 1, 10, 15, 20 or 30 dots shared less in most cases; 5 was chosen on two of the samples and checked on the third. On the UMAP map used before, the best rule shared only about 10% with 10,000 vectors, and the nearest dot alone or UMAP's own `inverse_transform` shared less. Hover texts and the table show cosine similarities, higher is closer.

A map of 3,000 vectors takes about 10 to 40 s, and a map of 10,000 vectors 44 s in 2-D and 94 s in 3-D (one probe each on an i7-1265U); it is drawn when you open the dataset, and then kept in memory. A search does not wait for it. openTSNE is imported only when a map is drawn, so a benchmark run never loads it. Only the drawn and the searched rows are read from disk, so memory stops growing at 100,000 vectors: at 1,024 dimensions, with one HNSW index, the search took 1.3 GB. The first search on that many vectors took 36 s, of which the HNSW build took 31 s (`M` 16, `efConstruction` 100, up to 8 threads; the highest settings take minutes). On 100,000 GloVe-100 vectors it took 10 s, and the next one with another `efSearch` 0.02 to 1 s, because the index and the places on the map are kept. All are single probes on the same laptop. Up to 10,000 vectors the index is built on one thread, so the same settings always give the same graph; above that, two builds can differ slightly.

The first request after the server starts also checks the dataset's SHA-256, which reads the whole file once. `vecbench serve --data-dir DIR` points the playground at another data folder.

## Ask a question

The question field is the first thing on the page of a dataset. It works when the model that made the vectors is known. If it is not, and the dataset has text, the page asks for it: BGE-M3 on this computer, or your own model with its address, its name and its key, or "I do not know", which makes a second dataset with new BGE-M3 vectors. The first two run `vecbench model check` ([how it checks](#check-the-model-for-questions)). Without text the field is off. A question does not need the map.

The model that made the dataset's vectors embeds the question, and the search uses that vector, so it is not a guess like a spot's. Once the map is drawn, the question also lands on it, about where its vector lies: openTSNE places it among the fitted dots, and the search does not use that place. The question stays when you change the sample, the index or the dimension; a click or a drag on the map goes back to searching from a spot.

With BGE-M3, the first question takes longer, because the server checks and loads the 586 MB model: about 5 s when the file is in the disk cache, and up to 40 s when it is not; in one probe on the reference laptop, on about 3,000 vectors, later questions took 0.5 to 0.8 s, of which 45 to 77 ms made the vector, and the server used 1.3 GB of memory.

With BGE-M3 the question goes only to your own server; with your own model it also goes to that model's address, and the page names that address first. It goes there again when you change a setting, and when the map is ready after you asked, because each of these searches again. While [Relevance](#relevance-of-the-chunks) is on, it goes to Cloudflare too. The server does not store or log it. The key of your own model stays in the memory of the server, so after a restart the page asks for it again when a question fails.

## The numbers of a search

Under the search field stand the numbers of the query on screen, a question or a spot on the map: recall@K, the search latency, the speedup over exact search and, for IVF, how many vectors were scanned. FAISS does not count them for HNSW here, so nothing is shown for it. The latency is the median of up to 25 repeats of this one query on the server, without the time that a model needs for the question. Exact and approximate search take turns. **Query details** also shows the fastest and the slowest repeat.

The speedup compares the two medians. It is shown only when the usual time of one search lies outside every repeat of the other; if not, the page says that there is no measurable difference. The benchmarks use a stricter rule, that the gap must be larger than the range over the runs. For one query of a few microseconds that rule says nothing: one interruption by the system makes the range many times longer than the search. While the map is drawn, it uses 4 threads, so the times measured then are marked, and measured again when it is ready.

These numbers are no benchmark: the next query can have others. The [recommended settings](#recommended-settings) and the [benchmarks](benchmarks.md) measure many queries.

## Retrieved chunks

Recall says how many results an approximate search lost, not what they were. The list **Retrieved chunks** starts with one sentence (how many of the nearest chunks were missed, and the rank of the best of them), lists the chunks exact search found with the missed ones marked, and lists the chunks that took their places. A click on a chunk opens its whole text. A chunk under the pointer gets a ring on the map, and a mark under the pointer lights up its chunk. For data without text, the list shows the ids. A weak HNSW graph can lose the best text for a question while it still returns ten texts, and nothing in its answer says so; raise `M`, `efConstruction` or `efSearch` and the text comes back.

When BGE-M3 finds no text close to the question (best cosine similarity below 0.5), the page says that the texts may hold no answer: exact search still returns its ten nearest texts, their scores are close together, an approximate search loses more of them, and the loss costs little. The limit is a hint chosen in a probe, not a rule. Once the chunks are rated, their [relevance](#relevance-of-the-chunks) says it instead.

## Relevance of the chunks

Recall counts the lost chunks. It does not say if a lost one mattered. **Relevance**, the last part of the settings, asks a second model, a reranker: [BGE Reranker Base](https://huggingface.co/BAAI/bge-reranker-base), which runs on [Cloudflare Workers AI](https://developers.cloudflare.com/workers-ai/models/bge-reranker-base/). A vector search compares two vectors that were made apart; this model reads your question and one chunk together, and predicts how relevant the chunk is, from 0 to 1. It is off at first, and for every dataset again. It needs a typed question and data with text: a spot on the map has no words.

**What leaves your computer.** While it is on, your question and the chunks that one of the two searches found go to `api.cloudflare.com`. After a change of a setting, your question goes there again, but only with the chunks that are new for it, and the page says how many were sent. Cloudflare [says](https://developers.cloudflare.com/workers-ai/platform/data-usage/) that it does not keep them after the answer and does not train models with them.

**Your account.** You need an account ID and an API token:

1. In the Cloudflare dashboard, open **Workers AI** and choose **Use REST API** ([Cloudflare's steps](https://developers.cloudflare.com/workers-ai/get-started/rest-api/)).
2. Create a Workers AI API token there and copy it. A token that you make elsewhere needs the permissions *Workers AI - Read* and *Workers AI - Edit*.
3. Copy the account ID from the same page.

Type both on the page, where the server keeps them in memory until it ends, or set `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` before you start it. Cloudflare bills in neurons, of which 10,000 are free each day; by its [price list](https://developers.cloudflare.com/workers-ai/platform/pricing/) (read on 2026-12-28), one question with 11 chunks of 500 tokens takes about 2.

**What you see.**

- Each chunk has its relevance next to its cosine similarity. A click on **Relevance** or **Cosine** sorts the list by it. Sorted by relevance, it is one list with the chunks of both searches.
- A missed chunk with 0.50 or more is marked as **missed, relevant**. 0.50 is the middle of the scale: a choice, not a measured limit.
- One or two sentences say what the loss means for this question, for example "HNSW missed the most relevant chunk (0.97). The best one that it returned has 0.41." When no chunk reaches 0.50, the page says that the texts may hold no answer.
- **Color the map by relevance** gives the marks on the **Projection** the color of their relevance. Their shapes still say found, missed and approximate only. All other dots are gray then, because only found chunks are rated.

What to know:

- **It is a prediction, not the truth.** It changes no search result, no recall and no time.
- **Only the found chunks are rated.** A relevant chunk that neither search returned stays unknown. A higher `K` shows more of them.
- **The model was made for English and Chinese.** For a question or a text in another language, the numbers can be wrong.
- **Of a long chunk, it reads only the start.** In a test on 2027-01-02, an answer at the start of a long text got 0.98, and the same answer after more than 1,200 other words got 0.00. Cloudflare does not say where it cuts. The makers' own example cuts question and chunk together at 512 tokens, which are about 400 English words.
- When there is no answer, the page says why in Cloudflare's words, for example that the token is wrong or that the free amount of the day is used up. The search goes on working.

See [how the number is made](methodology.md#predicted-relevance-of-chunks).

## Your real database

Everything above runs on the copy, so it shows what a fast index can lose, not what your own server loses. For a copy of a Qdrant collection, the view **Live database** has the button **Test this search on my Qdrant** once you have searched. It sends the search on the page, from a question or from a spot, to the collection that the copy came from. Nothing goes there before you click.

It sends two searches in one request: one as an app sends it, and one with `exact: true`, which compares every vector and ignores the HNSW index and quantized vectors. The second one gives the right texts, so the test does not depend on the copy: a text that you added or removed since cannot look like a loss. A text with the same score as a right one counts as right, because which of two equal texts gets the last place is chance.

If your app sends an `hnsw_ef`, type it in; without one, Qdrant uses its own. Type a higher value to see if the lost texts come back.

The card also says how many vectors Qdrant has in its HNSW index, by its own count. Qdrant builds that index only when a collection is large enough (`indexing_threshold`, by default 10,000 kB of vectors, about 2,500 vectors of 1,024 numbers). Below that it compares every vector and loses nothing.

What to know:

- **One search is one try.** Another question can lose more or fewer texts.
- **It is the vector search alone.** Filters, hybrid search and rerankers of your app are not part of it.
- **The exact search reads the whole collection**, so on a large one it takes longer and uses the server. The page gives up after 30 s.
- It works with cosine and dot distance. A collection in strict mode must allow exact search (`search_allow_exact`).
- A copy with [new vectors](#new-vectors-from-the-text-with-bge-m3) has no live test, and the page does not offer one: your database holds other vectors. Use the copy that they were made from.
- The speed is not shown: the network would be part of it.
- The server keeps the key of your Qdrant in memory only. After a restart the page asks for it again when the test fails, or it comes from `QDRANT_API_KEY`.

## Recommended settings

Under **Recommended settings**, in the panel, the button **Find the best settings** runs `vecbench advise` on the dataset. Then the page names the best index overall and the best fast index for a recall of 0.95, and one button sets the search to the fast one. That button is off when the setting is outside the limits of the page. **How this was measured** holds the reasons, a choice of recall (0.90, 0.95 or 0.99) and **Measure again**.

## Map quality

The colors of the **Projection** show where the map can be trusted. Each dot's color is its vector's neighborhood recall@K, the share of its K nearest neighbors in full dimension (cosine) that are also among its K nearest dots. Both searches are exact, run over the same sampled vectors and leave the vector itself out.

**Map quality**, in the legend, is the key to the colors, and a click on it opens the numbers behind them. The scale is always 0 to 100%, from violet (poor) through blue and cyan to mint (excellent), for every K and every map, so colors can be compared; most of a GloVe-100 map is violet and blue because the map loses most neighbors. Above the scale, a histogram shows how many vectors have each recall. The K slider goes from 1 to 200, along the map's mean recall and the recall of a random map, K / (N − 1), which grows with K; play visits each step in turn. The dots never move: only the colors change. "Smooth colors" averages each color over the dot and its 15 nearest dots to show regions; every number stays raw.

Click a dot to inspect it: preserved neighbors (near in both spaces, thin white rings), displaced neighbors (true neighbors drawn farther away, coral rings) and false neighbors (near on the map only, amber diamonds), each with its true rank, map rank and similarity. Vectors are named by their dataset row, as in a search result. For a dataset imported with its text, the inspector also shows the vector's text and source id, and the start of each neighbor's text; the stored GloVe-100 file holds no words.

The colors come after the map: until then all dots are gray-blue. Measuring them adds about 0.4 s for 3,000 vectors and 3.5 s for 10,000 (one probe each, i7-1265U). See [the definitions and limits](methodology.md#neighborhood-recall-per-vector-the-map-quality-view).

The map of a stored dataset keeps about a quarter of each vector's 10 nearest neighbors among its 10 nearest dots (0.259 for 3,000 GloVe-100 vectors in 2-D, 0.282 in 3-D); no measured setting of t-SNE, UMAP or PCA kept measurably more. The line next to **Vector space** shows the value of each map.

## Made-up points

<p align="center">
  <img alt="The 3-D playground: exact search and HNSW search side by side on 3,000 seeded points. The view rotates; the query moves with the arrow keys and recall@10 rises from 0.00 to 1.00" src="playground-3d.gif" width="900">
</p>

The 3-D view with its default, deliberately weak HNSW graph (`M` 3, `efConstruction` 8, `efSearch` 10) on 3,000 seeded points. At the starting query, HNSW misses all 10 true neighbors (coral rings) and returns other points (amber diamonds). Each arrow-key move of the query runs a new search: the first one already finds 9 of the 10, and inside the dense cluster recall@10 reaches 1.00.

The **Made-up points** under **Learn** are searched in **2-D or 3-D with Euclidean distance**, so that "near on screen" means "near in the search". It is for intuition only: in 2-D and 3-D, HNSW misses mostly with small `M` and `efConstruction`, while at 100 or 128 dimensions the same index misses far more often ([the results](benchmarks.md)).

Both views share one set of defaults, so switching from 2-D to 3-D shows what one more dimension does: with the default graph, recall@10 drops from about 0.72 to 0.56 (a probe over 200 random queries).

Both dimensions are drawn with three.js, which loads the first time a page draws points. Exact and approximate search sit side by side with one camera (or one each, with "Sync cameras" off): in 3-D drag to rotate, in 2-D drag to pan, scroll to zoom, drag the query itself to move it (searched on release), click a point (3-D) or any spot (2-D) to search from there, and hover any point for its id, rank and distance. The coordinates are the vectors themselves, not a projection, so the search sphere (a circle in 2-D) is exact: it reaches the k-th true neighbor, every true neighbor lies within it and every approximate-only result on or outside it. Correct matches are mint discs, missed neighbors coral rings, approximate-only results amber diamonds; the legend hides any of them. While a newer request runs, the result on screen dims.

IVF misses are easy to see: the points of the `nprobe` scanned cells are brighter, and a true neighbor just across the border of a cell that was not scanned is lost; raising `nprobe` scans more cells. With small cells, some result slots stay empty, and each counts as a miss. Each IVF cell needs at least 39 points (FAISS k-means asks for them), which caps `nlist`. Each request builds its own indexes on one FAISS thread; limits on every parameter keep a request under about half a second on the reference laptop.

## Import vectors with a command

`./start.sh` has already installed the extras named here. Without it, install them with the command in the table.

Any stored dataset runs through the same benchmark: `uv run vecbench bench --preset smoke --dataset NAME` runs the smoke sweeps on it, `--preset full` the full ones.

| Source | Command | Needs |
|---|---|---|
| Local file | `uv run vecbench data import file vectors.npy --name mine` | A `.npy` file with one 2-D array, or an `.hdf5` file in the ann-benchmarks layout |
| Amazon S3 Vectors | `uv run vecbench data import s3vectors --bucket B --index I --region R --name mine` | The `s3vectors` extra (`uv sync --extra s3vectors`), AWS credentials with `s3vectors:GetIndex`, `ListVectors` and `GetVectors`; `--profile P` picks an AWS profile |
| Qdrant | `uv run vecbench data import qdrant --url http://localhost:6333 --collection C --name mine` | The `qdrant` extra (`uv sync --extra qdrant`); `QDRANT_API_KEY` if the server needs a key |

To keep the text behind the vectors, name the field that holds it: `--text-field body` for a Qdrant payload field, `--text-key body` for an S3 Vectors metadata key. The import then stores that text and the point id or key of every vector in `data/mine/text.jsonl`, and the playground shows them. No other field is stored, and without the option none is read. The text never enters a benchmark result, and the vectors keep the same SHA-256 with or without it. A stored dataset is never changed, so to add text to one, import it again under a new name.

The vectors of S3 Vectors and Qdrant are read once and searched offline with FAISS. Their own search is asked only by the [live test](#your-real-database), and it is never timed. A source without its own query set (a `.npy` file, S3 Vectors, Qdrant) gets a seeded random sample of its vectors held out as queries (`--n-queries`, default 1,000 but at most a fifth of the vectors; `--seed`), and those vectors leave the base. Vectors are sorted by key or point id first, so the same content always gives the same stored dataset and SHA-256. Credentials come from the usual places (boto3's chain, `QDRANT_API_KEY`) and are never stored. Stored datasets live in `data/` (git-ignored); a result names the dataset and the kind of source, never a bucket, index, URL or path.

## New vectors from the text, with BGE-M3

A dataset stored with text can get new vectors from [BGE-M3](https://huggingface.co/BAAI/bge-m3), a multilingual text embedding model that runs here on the CPU:

```bash
uv sync --extra rag                                             # onnxruntime and tokenizers
uv run vecbench data embed --from mine --name mine-bge          # downloads the model once, 586 MB
```

The new dataset holds one 1,024-d vector per text and keeps the texts, their source ids and the same held-out queries; `mine` does not change. The model is the int8 ONNX version from [Xenova/bge-m3](https://huggingface.co/Xenova/bge-m3) (MIT), pinned to one commit by size and SHA-256 and kept in `data/.models/`. Only the model is quantized; the vectors are float32. A text longer than 512 tokens is cut, and the command says how many were. Vectors without text are left out. Each text is embedded on its own, never in a padded batch, so its vector does not depend on the other texts. The texts stay on this machine: ONNX Runtime would send usage data to Microsoft by default, and vecbench turns that off before it loads.

## Check the model for questions

A question can be compared only with vectors of the model that made them, and a database does not tell which model that was. So the model is checked once:

```bash
uv run vecbench model check --dataset mine                      # was it BGE-M3? (extra: rag)
uv run vecbench model check --dataset mine \
  --url https://llm.example/v1 --model my-embedding-model     # or your own; its key in QUESTION_MODEL_API_KEY
```

The check embeds up to 20 of the stored texts again and compares the vectors with the stored ones: at least 90% of the texts must have their own vector as the nearest one, and the median cosine similarity must be at least 0.85 ([why](methodology.md#imported-datasets-not-published)). Vectors that BGE-M3 made elsewhere can so take questions without new vectors. A model that fails is not used, and the command says what the numbers were and the most likely reason. The result counts only for these vectors.

Your own model needs an OpenAI-style `/embeddings` address, such as a gateway or a local model server. **The checked texts and every later question are sent to that address**; the search itself stays on this computer, and the page names the address before you ask. The key is read from `QUESTION_MODEL_API_KEY` or typed in a request, and is never written. If something stood in front of each text when its vector was made, give it with `--text-prefix`; if the model wants something in front of each question, with `--question-prefix`, which the check cannot test. Not supported: vectors shortened with the `dimensions` option of an API, and models without such an address.

## Which index for your data?

```bash
uv run vecbench advise --dataset mine                                   # measures, then advises
uv run vecbench advise --result results/glove-100.json --target-recall 0.9   # reads a result, runs nothing
```

`advise` runs the benchmark protocol on all vectors of a stored dataset, with HNSW and IVF settings sized to their number, and gives two answers with the measured numbers behind them. The **best fast index** is the HNSW or IVF setting with the lowest median p50 latency among those that reach the recall target (default 0.95). Settings whose latency ranges overlap with it count as equally fast; among them the smallest index wins, then the shortest build. The **best index overall** is exact search while its p50 latency is at most 10 ms, because it misses nothing; above that it is the best fast index, if one reaches the target and is measurably faster. For the published [GloVe-100 result](benchmarks.md#glove-100-real-word-vectors) and recall 0.95 it names the setting the results name, HNSW `M` 32, `efConstruction` 200, `efSearch` 512; for recall 0.9 it names IVF with 4,096 cells and `nprobe` 128, because its latency range overlaps with that of the fastest HNSW setting and its index is smaller. A run takes about a minute for a few thousand vectors and hours for a million. The result stays in `data/.advice/`, where the playground reads it. The advice holds for the machine it ran on and for the dataset's own queries. The recall is an average over them: one query can lose more, most of all when no vector is close to it, and only exact search never loses one. See [the rules](methodology.md#index-advice).
