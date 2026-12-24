"""Command line entry point: ``vecbench <command>``."""

import argparse
import ipaddress
import json
import math
import signal
import sys
import threading
import time
import webbrowser
from collections.abc import Sequence
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from pathlib import Path

import uvicorn
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from pydantic import ValidationError

from vecbench.advice import DEFAULT_TARGET_RECALL, advice_path, advise
from vecbench.api import create_app
from vecbench.bench import PRESETS, configure, run_benchmark, sweep_for
from vecbench.databases import import_qdrant, import_s3vectors
from vecbench.embed import BGE_M3, MODELS_FOLDER, embed_dataset, fetch_model, load_embedder
from vecbench.environment import GitState, read_git_state
from vecbench.files import write_atomically
from vecbench.projection_bench import (
    GLOVE_NAME,
    GLOVE_SHA256,
    PUBLISHED_PRESETS,
    ProjectionBenchResult,
    report_table,
    result_path,
    run_projection_bench,
)
from vecbench.projection_bench import PRESETS as PROJECTION_PRESETS
from vecbench.question_model import (
    BUILT_IN,
    KEY_VARIABLE,
    QuestionModel,
    check_model,
    model_url,
)
from vecbench.report import render_report
from vecbench.results import (
    DEFAULT_RESULTS_DIR,
    PUBLICATIONS,
    BenchConfig,
    BenchmarkResult,
    InvalidResultError,
    is_published,
    load_published,
    load_result,
    output_paths,
    write_result,
)
from vecbench.sources import (
    ANN_BENCHMARKS,
    DEFAULT_HELD_OUT_QUERIES,
    DEFAULT_SPLIT_SEED,
    import_ann_benchmarks,
    import_file,
)
from vecbench.store import (
    DEFAULT_DATA_ROOT,
    Manifest,
    StoredDatasetError,
    check_new_dataset,
    read_manifest,
)

DEFAULT_PAGE = Path("docs/benchmarks.md")
"""The page that shows the published results."""
DEFAULT_WEB = Path("frontend/dist")
DOWNLOADS = ".downloads"
"""Folder for downloaded source files inside the data folder. Dataset names cannot start
with a dot, so it never collides with a stored dataset."""
IMPORT_HINT = "Import it first: see `vecbench data import --help`."


def _progress(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def _fail(message: str) -> int:
    """Print ``message`` to stderr and return the exit code of a failed command."""
    print(message, file=sys.stderr)
    return 2


def _dataset_error(error: OSError | ValueError) -> int:
    """A stored dataset that is missing (with how to import it) or cannot be used."""
    hint = f". {IMPORT_HINT}" if isinstance(error, FileNotFoundError) else ""
    return _fail(f"cannot use the dataset: {error}{hint}")


def _render(result: BenchmarkResult, charts: Path, page: Path) -> int:
    try:
        written = render_report(result, charts_dir=charts, page=page)
    except (OSError, ValueError) as error:
        return _fail(f"cannot update the report: {error}")
    for path in written:
        print(f"wrote {path}")
    return 0


def _bench_published(args: argparse.Namespace) -> int:
    """Run every published preset into its fixed result file, then report if asked."""
    if args.out is not None or args.charts is not None or args.dataset is not None:
        return _fail(
            "--published writes every published result to its fixed place; "
            "it takes no --out, --charts or --dataset"
        )
    # Read once: each run writes its result file, which git tracks, and the next run
    # would record that file as a change to the code.
    git = read_git_state()
    for publication in PUBLICATIONS:
        out, charts = output_paths(publication.preset)
        code = _bench_one(
            publication.preset,
            runs=args.runs,
            dataset=None,
            data_dir=args.data_dir,
            out=out,
            charts=charts,
            page=None,
            git=git,
        )
        if code != 0:
            return code
    # Reports only after every run: a report rewrites the results page, and a run that started
    # after it would record the tree as having uncommitted changes.
    return _render_published(args.page) if args.report else 0


def _bench(args: argparse.Namespace) -> int:
    if args.published:
        return _bench_published(args)
    changed = args.runs is not None or args.dataset is not None
    if changed and args.out is None and is_published(args.preset):
        return _fail(
            f"{args.preset} is a published preset: a run with --runs or --dataset would "
            "replace its published result; give --out to write it elsewhere"
        )
    out, charts = output_paths(args.preset)
    return _bench_one(
        args.preset,
        runs=args.runs,
        dataset=args.dataset,
        data_dir=args.data_dir,
        out=args.out or out,
        charts=args.charts or charts,
        page=args.page if args.report else None,
    )


def _bench_one(
    preset: str,
    *,
    runs: int | None,
    dataset: str | None,
    data_dir: Path,
    out: Path,
    charts: Path,
    page: Path | None,
    git: GitState | None = None,
) -> int:
    """Run one preset, write its result to ``out``, and report into ``page`` if given.

    ``runs`` overrides the preset's run count; ``dataset`` names a stored dataset to use
    instead of the preset's data.
    """
    try:
        stored = None if dataset is None else read_manifest(data_dir, dataset)
    except (FileNotFoundError, ValueError) as error:
        return _dataset_error(error)
    try:
        config = configure(preset, runs=runs, stored=stored)
    except ValidationError as error:
        return _fail(f"invalid configuration: {error}")
    result = _run_to_file(config, data_dir=data_dir, out=out, git=git)
    if isinstance(result, int):
        return result
    return _render(result, charts, page) if page is not None else 0


def _run_to_file(
    config: BenchConfig, *, data_dir: Path, out: Path, git: GitState | None = None
) -> BenchmarkResult | int:
    """Run one configuration and write its result, or return the exit code of a failure."""
    started = time.perf_counter()
    try:
        result = run_benchmark(config, progress=_progress, data_root=data_dir, git=git)
    except (FileNotFoundError, StoredDatasetError) as error:
        return _dataset_error(error)
    try:
        write_result(result, out)
    except OSError as error:
        return _fail(f"cannot write the result {out}: {error}")
    cases = sum(len(index.searches) for index in result.indexes)
    print(
        f"wrote {out}: {len(result.indexes)} indexes, {cases} search cases, "
        f"{config.runs} runs, {time.perf_counter() - started:.0f} s"
    )
    return result


def _advise(args: argparse.Namespace) -> int:
    if args.result is not None:
        try:
            result = load_result(args.result)
        except (FileNotFoundError, InvalidResultError) as error:
            return _fail(f"cannot read the result {args.result}: {error}")
    else:
        try:
            config = sweep_for(read_manifest(args.data_dir, args.dataset))
        except (FileNotFoundError, ValueError) as error:
            return _dataset_error(error)
        run = _run_to_file(
            config, data_dir=args.data_dir, out=advice_path(args.data_dir, args.dataset)
        )
        if isinstance(run, int):
            return run
        result = run
    advice = advise(result, args.target_recall)
    best = "exact search" if advice.best == "exact" else "the fast index"
    fast = "none" if advice.fast is None else advice.fast.label
    print(
        f"{result.dataset.description}: {advice.n_base:,} vectors, {advice.dim}-d, "
        f"{advice.n_queries:,} queries, target recall@{advice.k} {advice.target_recall:g}\n\n"
        f"Best overall: {best}\n  {advice.best_reason}\n\n"
        f"Best fast index: {fast}\n  {advice.fast_reason}\n\n"
        "Measured on this machine with the dataset's own queries. The recall is an average: one "
        "query can lose more, most of all when no vector is close to it."
    )
    return 0


def _import_ann_benchmarks(args: argparse.Namespace) -> int:
    spec = ANN_BENCHMARKS[args.dataset]
    try:
        manifest = import_ann_benchmarks(
            spec,
            root=args.data_dir,
            downloads=args.data_dir / DOWNLOADS,
            file=args.file,
            progress=_progress,
        )
    except (OSError, ValueError) as error:
        return _fail(f"cannot import {spec.name}: {error}")
    agreement = manifest.ground_truth_agreement
    neighbors = (
        "no published neighbors were compared"
        if agreement is None
        else f"FAISS exact search agrees with the published neighbors on {agreement:.4f} of the "
        "top-10 results"
    )
    print(
        f"imported {manifest.name}: {manifest.n_base:,} base vectors, {manifest.n_queries:,} "
        f"queries, {manifest.dim}-d; SHA-256 {manifest.sha256}; {neighbors}"
    )
    return 0


def _print_import_summary(manifest: Manifest) -> int:
    split = (
        f"queries held out with seed {manifest.split_seed}"
        if manifest.query_split == "held_out"
        else "the source's own queries"
    )
    print(
        f"imported {manifest.name}: {manifest.n_base:,} base vectors, {manifest.n_queries:,} "
        f"queries, {manifest.dim}-d ({split}); SHA-256 {manifest.sha256}"
    )
    if manifest.text is not None:
        missing = manifest.text.missing
        without = f"{missing:,} {'vector has' if missing == 1 else 'vectors have'} none"
        print(f"text kept from the field {manifest.text.field!r} ({without})")
    return 0


def _import_file(args: argparse.Namespace) -> int:
    try:
        manifest = import_file(
            args.path,
            root=args.data_dir,
            name=args.name,
            n_queries=args.n_queries,
            seed=args.seed,
            progress=_progress,
        )
    except (OSError, ValueError) as error:
        return _fail(f"cannot import {args.path}: {error}")
    return _print_import_summary(manifest)


def _import_s3vectors(args: argparse.Namespace) -> int:
    try:
        manifest = import_s3vectors(
            bucket=args.bucket,
            index=args.index,
            region=args.region,
            profile=args.profile,
            text_key=args.text_key,
            root=args.data_dir,
            name=args.name,
            n_queries=args.n_queries,
            seed=args.seed,
            progress=_progress,
        )
    except (OSError, ValueError) as error:
        return _fail(f"cannot import from S3 Vectors: {error}")
    return _print_import_summary(manifest)


def _import_qdrant(args: argparse.Namespace) -> int:
    try:
        manifest = import_qdrant(
            url=args.url,
            collection=args.collection,
            vector_name=args.vector_name,
            text_field=args.text_field,
            root=args.data_dir,
            name=args.name,
            n_queries=args.n_queries,
            seed=args.seed,
            progress=_progress,
        )
    except (OSError, ValueError) as error:
        return _fail(f"cannot import from Qdrant: {error}")
    return _print_import_summary(manifest)


def _data_embed(args: argparse.Namespace) -> int:
    models = args.data_dir / MODELS_FOLDER
    try:
        check_new_dataset(args.data_dir, args.name)  # before a download of hundreds of MB
        old = read_manifest(args.data_dir, args.source)
        if old.text is None:
            return _fail(
                f"cannot embed {args.source}: it holds no text; import it again with its text"
            )
        fetch_model(models, BGE_M3, _progress)
        manifest = embed_dataset(
            args.data_dir, args.source, args.name, load_embedder(models, BGE_M3), _progress
        )
    except (OSError, ValueError) as error:
        return _fail(f"cannot embed {args.source}: {error}")
    embedding = manifest.embedding
    if embedding is None:
        raise RuntimeError(f"the manifest of {manifest.name} names no embedding model")
    left_out = old.n_base + old.n_queries - manifest.n_base - manifest.n_queries
    print(
        f"embedded {args.source} as {manifest.name} with {embedding.model}: "
        f"{manifest.n_base:,} base vectors, {manifest.n_queries:,} queries, {manifest.dim}-d; "
        f"SHA-256 {manifest.sha256}\n"
        f"left out without text: {left_out:,}; cut to the model's input length: "
        f"{embedding.truncated:,}"
    )
    return 0


def _model_check(args: argparse.Namespace) -> int:
    if (args.url is None) != (args.model is None):
        return _fail("--url and --model belong together: give both, or none for BGE-M3")
    try:
        model = QuestionModel(
            name=args.model or BUILT_IN.name,
            url=None if args.url is None else model_url(args.url),
            question_prefix=args.question_prefix,
        )
        check = check_model(
            args.data_dir, args.dataset, model, text_prefix=args.text_prefix, progress=_progress
        )
    except (OSError, ValueError) as error:
        return _fail(f"cannot use this model for questions to {args.dataset}: {error}")
    where = "stay on this computer" if model.host is None else f"go to {model.host}"
    print(
        f"{args.dataset} takes questions with {model.name}: {check.found} of {check.texts} stored "
        f"texts found their own vector again, median similarity {check.similarity:.3f}; "
        f"questions {where}"
    )
    return 0


def _add_stored_dataset_args(parser: argparse.ArgumentParser, *, npy_only: bool) -> None:
    """The arguments of every import that writes a stored dataset with held-out queries.

    With ``npy_only`` the seed defaults to None, like the query count always does, so the
    importer can tell an option that was given from its default and refuse it for a file with
    its own queries.
    """
    only = ".npy only: " if npy_only else ""
    parser.add_argument("--name", required=True, help="name of the stored dataset")
    parser.add_argument(
        "--n-queries",
        type=int,
        help=f"{only}vectors to hold out as queries (default {DEFAULT_HELD_OUT_QUERIES:,}, "
        "at most a fifth of the vectors)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None if npy_only else DEFAULT_SPLIT_SEED,
        help=f"{only}seed of the held-out sample (default {DEFAULT_SPLIT_SEED})",
    )
    parser.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_ROOT, help="folder of stored datasets"
    )


def _render_published(page: Path) -> int:
    """Redraw the charts and the results block of every published result from its file."""
    for publication in PUBLICATIONS:
        path = DEFAULT_RESULTS_DIR / publication.result_file
        try:
            result = load_published(DEFAULT_RESULTS_DIR, publication)
        except FileNotFoundError:
            return _fail(f"no result file at {path}; run `vecbench bench --published` first")
        except InvalidResultError as error:
            return _fail(f"invalid result file {path}: {error}; run `vecbench bench --published`")
        code = _render(result, publication.charts, page)
        if code != 0:
            return code
    return 0


def _report(args: argparse.Namespace) -> int:
    if args.result is None:
        return _render_published(args.page)
    try:
        result = load_result(args.result)
    except FileNotFoundError:
        return _fail(f"no result file at {args.result}; run `vecbench bench` first")
    except InvalidResultError as error:
        return _fail(f"invalid result file {args.result}: {error}; run `vecbench bench` again")
    return _render(result, args.charts or output_paths(result.config.preset)[1], args.page)


LOCAL_HOST_NAMES = ("localhost", "127.0.0.1", "[::1]")
"""The names a browser on this machine uses for it."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:  # a host name: it may resolve to any interface
        return False


def _open_when_ready(host: str, port: int) -> None:
    """Open the page in the browser once vecbench answers there."""
    while True:
        try:
            with closing(HTTPConnection(host, port, timeout=5)) as connection:
                connection.request("GET", "/api/health")
                if connection.getresponse().status == 200:
                    break
        except (OSError, HTTPException):  # not listening yet
            pass
        time.sleep(0.2)
    webbrowser.open(f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}")


def _serve(args: argparse.Namespace) -> int:
    if not (args.web / "index.html").is_file():
        print(
            f"no built web app in {args.web}: serving the API only "
            "(build it with `npm run build` in frontend/)",
            file=sys.stderr,
        )
    local = _is_loopback(args.host)
    if not local:
        print(
            f"warning: the API has no authentication; listening on {args.host} exposes it to "
            "that network, so it can only be read: connecting and importing data are off, and so "
            "are questions to your own model",
            file=sys.stderr,
        )
    app = create_app(
        results_dir=args.results_dir, data_dir=args.data_dir, web_dir=args.web, local=local
    )
    if local:
        # A web page can point its own name at 127.0.0.1 (DNS rebinding) and then read this API,
        # which may hold private text. Its requests still carry that name.
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=[*LOCAL_HOST_NAMES, args.host])
    if args.open:
        # In a thread of its own: the server takes this one, and a browser can block its caller.
        threading.Thread(target=_open_when_ready, args=(args.host, args.port), daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _openapi(args: argparse.Namespace) -> int:
    schema = create_app(results_dir=DEFAULT_RESULTS_DIR, data_dir=DEFAULT_DATA_ROOT).openapi()
    text = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    if args.out is None:
        sys.stdout.write(text)
    else:
        write_atomically(args.out, lambda tmp: tmp.write_text(text))
    return 0


def _projection_one(
    preset: str, *, dataset: str, data_dir: Path, out: Path, git: GitState | None
) -> int:
    expect = GLOVE_SHA256 if dataset == GLOVE_NAME else None
    try:
        result = run_projection_bench(
            preset,
            PROJECTION_PRESETS[preset],
            dataset=dataset,
            expect_sha256=expect,
            data_root=data_dir,
            progress=_progress,
            git=git,
        )
    except (FileNotFoundError, StoredDatasetError) as error:
        return _dataset_error(error)
    try:
        result.write(out)
    except OSError as error:
        return _fail(f"cannot write {out}: {error}")
    print(f"wrote {out}")
    if result.failed_runs:
        return _fail(f"{result.failed_runs} runs failed; see the errors in {out}")
    return 0


def _projection_bench(args: argparse.Namespace) -> int:
    if args.published:
        if args.out is not None or args.dataset is not None:
            return _fail("--published writes to fixed places; it takes no --out or --dataset")
        # Read once: each run writes a result file that git tracks.
        git = read_git_state()
        for preset in PUBLISHED_PRESETS:
            code = _projection_one(
                preset, dataset=GLOVE_NAME, data_dir=args.data_dir, out=result_path(preset), git=git
            )
            if code != 0:
                return code
        return 0
    dataset = args.dataset or GLOVE_NAME
    if args.out is None and args.preset in PUBLISHED_PRESETS and dataset != GLOVE_NAME:
        return _fail(
            f"{args.preset} is a published preset: a run on another dataset would replace its "
            "published result; give --out to write it elsewhere"
        )
    out = args.out or result_path(args.preset)
    return _projection_one(args.preset, dataset=dataset, data_dir=args.data_dir, out=out, git=None)


def _projection_report(args: argparse.Namespace) -> int:
    try:
        result = ProjectionBenchResult.read(args.result)
    except (OSError, UnicodeDecodeError, ValidationError) as error:
        return _fail(f"cannot read {args.result}: {error}")
    print(report_table(result), end="")
    return 0


def _add_projection_parser(
    commands: "argparse._SubParsersAction[argparse.ArgumentParser]",
) -> None:
    """vecbench projection bench|report: how much neighborhood each map keeps."""
    projection = commands.add_parser(
        "projection", help="benchmark the 2-D and 3-D maps (t-SNE, UMAP, PCA) of a stored dataset"
    )
    actions = projection.add_subparsers(dest="projection_command", required=True)
    bench = actions.add_parser("bench", help="run a projection preset and write its result JSON")
    which = bench.add_mutually_exclusive_group(required=True)
    which.add_argument("--preset", choices=sorted(PROJECTION_PRESETS))
    which.add_argument(
        "--published",
        action="store_true",
        help="run every published projection preset on GloVe-100 into results/",
    )
    bench.add_argument("--dataset", help=f"stored dataset (default: {GLOVE_NAME})")
    bench.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_ROOT, help="folder of stored datasets"
    )
    bench.add_argument(
        "--out", type=Path, help="result file (default: results/projection-<preset>.json)"
    )
    bench.set_defaults(handler=_projection_bench)
    report = actions.add_parser("report", help="print a projection result as a markdown table")
    report.add_argument("result", type=Path)
    report.set_defaults(handler=_projection_report)


def _add_report_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--charts", type=Path, help="SVG output folder (default: the preset's folder)"
    )
    parser.add_argument(
        "--page", type=Path, default=DEFAULT_PAGE, help="page to update (default: %(default)s)"
    )


def _add_bench_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """vecbench bench: run a preset or every published preset."""
    bench = commands.add_parser("bench", help="run the benchmark and write the result JSON")
    which = bench.add_mutually_exclusive_group()
    which.add_argument("--preset", choices=sorted(PRESETS), default="full")
    which.add_argument(
        "--published",
        action="store_true",
        help="run every published preset into its fixed result file (docs/benchmarks.md)",
    )
    bench.add_argument("--runs", type=int, help="override the preset's run count (>= 5)")
    bench.add_argument(
        "--dataset",
        help="run the preset's index sweeps on this stored dataset instead of its synthetic data",
    )
    bench.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_ROOT, help="folder of stored datasets"
    )
    bench.add_argument(
        "--out",
        type=Path,
        help="result file (default: results/<preset>.json, or the fixed "
        "file of a published preset)",
    )
    bench.add_argument(
        "--report", action="store_true", help="also write the charts and the results page"
    )
    _add_report_paths(bench)
    bench.set_defaults(handler=_bench)


def _recall_target(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"must be above 0 and at most 1, got {text}")
    return value


def _add_advise_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """vecbench advise: the best index and parameters for a dataset."""
    advise_ = commands.add_parser(
        "advise", help="measure which index and parameters suit a stored dataset"
    )
    which = advise_.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--dataset",
        help="benchmark this stored dataset with a sweep sized to it (minutes for thousands of "
        "vectors, hours for a million) and keep the result for the playground",
    )
    which.add_argument("--result", type=Path, help="read this benchmark result; runs nothing")
    advise_.add_argument(
        "--target-recall",
        type=_recall_target,
        default=DEFAULT_TARGET_RECALL,
        help="recall@k a fast index must reach (default: %(default)s)",
    )
    advise_.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_ROOT, help="folder of stored datasets"
    )
    advise_.set_defaults(handler=_advise)


def _add_report_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """vecbench report: redraw the charts and the results page."""
    report = commands.add_parser(
        "report", help="write the charts and the results page from results"
    )
    report.add_argument(
        "--result", type=Path, help="one result file (default: every published result)"
    )
    _add_report_paths(report)
    report.set_defaults(handler=_report)


def _add_serve_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """vecbench serve: the API and the built web app."""
    serve = commands.add_parser("serve", help="serve the API (and the web app, once built)")
    serve.add_argument(
        "--host",
        default="127.0.0.1",
        help="interface to listen on; the API has no authentication, so keep it on this machine",
    )
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--open", action="store_true", help="open the page in the browser")
    serve.add_argument(
        "--results-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="published results folder"
    )
    serve.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="folder of stored datasets: read by the playground, written by its imports",
    )
    serve.add_argument("--web", type=Path, default=DEFAULT_WEB, help="built frontend folder")
    serve.set_defaults(handler=_serve)


def _add_data_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """vecbench data import: one subcommand per source; vecbench data embed."""
    data = commands.add_parser("data", help="import or embed stored datasets")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    importer = data_commands.add_parser("import", help="import vectors from a source")
    sources = importer.add_subparsers(dest="source", required=True)
    ann = sources.add_parser(
        "ann-benchmarks", help="download and import a pinned public ann-benchmarks dataset"
    )
    ann.add_argument("--dataset", choices=sorted(ANN_BENCHMARKS), required=True)
    ann.add_argument(
        "--file", type=Path, help="import this downloaded copy instead of downloading it"
    )
    ann.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_ROOT, help="folder of stored datasets"
    )
    ann.set_defaults(handler=_import_ann_benchmarks)
    local = sources.add_parser("file", help="import vectors from a local .npy or .hdf5 file")
    local.add_argument("path", type=Path, help="a .npy file (2-D array) or an ann-benchmarks .hdf5")
    _add_stored_dataset_args(local, npy_only=True)
    local.set_defaults(handler=_import_file)
    s3 = sources.add_parser(
        "s3vectors", help="import every vector of an Amazon S3 Vectors index (extra: s3vectors)"
    )
    s3.add_argument("--bucket", required=True, help="vector bucket name")
    s3.add_argument("--index", required=True, help="vector index name")
    s3.add_argument("--region", help="AWS region (default: from your AWS configuration)")
    s3.add_argument("--profile", help="AWS profile to use (default: from your AWS configuration)")
    s3.add_argument(
        "--text-key",
        help="metadata key that holds each vector's text: also keep that text and the vector's "
        "key in the stored dataset (default: no metadata is read)",
    )
    _add_stored_dataset_args(s3, npy_only=False)
    s3.set_defaults(handler=_import_s3vectors)
    qdrant = sources.add_parser(
        "qdrant",
        help="import every point of a Qdrant collection (extra: qdrant; API key from "
        "QDRANT_API_KEY)",
    )
    qdrant.add_argument("--collection", required=True, help="collection name")
    qdrant.add_argument("--url", default="http://localhost:6333", help="Qdrant server URL")
    qdrant.add_argument(
        "--vector-name", help="the named vector to read, if the collection has several"
    )
    qdrant.add_argument(
        "--text-field",
        help="payload field that holds each point's text: also keep that text and the point id "
        "in the stored dataset (default: no payload is read)",
    )
    _add_stored_dataset_args(qdrant, npy_only=False)
    qdrant.set_defaults(handler=_import_qdrant)
    embed = data_commands.add_parser(
        "embed",
        help="make new vectors from the text of a stored dataset with BGE-M3 (extra: rag; "
        "downloads the model once, 586 MB)",
    )
    embed.add_argument(
        "--from", dest="source", required=True, help="stored dataset that holds text"
    )
    embed.add_argument("--name", required=True, help="name of the new stored dataset")
    embed.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_ROOT, help="folder of stored datasets"
    )
    embed.set_defaults(handler=_data_embed)


def _add_model_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """vecbench model check: may a model embed the questions to a stored dataset?"""
    model = commands.add_parser("model", help="the model that embeds typed questions")
    model_commands = model.add_subparsers(dest="model_command", required=True)
    check = model_commands.add_parser(
        "check",
        help="check that a model made the vectors of a stored dataset, then use it for questions",
        description="Embeds up to 20 stored texts again and compares the vectors with the stored "
        "ones. Without --url the model is BGE-M3 on this computer (extra: rag; downloads the "
        "model once, 586 MB). With --url these texts, and later every question, go to that "
        f"address, with the API key from {KEY_VARIABLE}.",
    )
    check.add_argument("--dataset", required=True, help="stored dataset that holds text")
    check.add_argument(
        "--url", help="your model's OpenAI-style API, for example http://localhost:11434/v1"
    )
    check.add_argument("--model", help="name of your model at that address")
    check.add_argument(
        "--text-prefix",
        default="",
        help="what stood in front of each text when its vector was made, for example 'passage: '",
    )
    check.add_argument(
        "--question-prefix",
        default="",
        help="what the model wants in front of each question, for example 'query: '; the check "
        "cannot test it",
    )
    check.add_argument(
        "--data-dir", type=Path, default=DEFAULT_DATA_ROOT, help="folder of stored datasets"
    )
    check.set_defaults(handler=_model_check)


def _add_openapi_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """vecbench openapi: the API schema as JSON."""
    openapi = commands.add_parser("openapi", help="print the API's OpenAPI schema as JSON")
    openapi.add_argument("--out", type=Path, help="write to this file instead of stdout")
    openapi.set_defaults(handler=_openapi)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vecbench", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for add in (
        _add_bench_parser,
        _add_advise_parser,
        _add_report_parser,
        _add_serve_parser,
        _add_data_parser,
        _add_model_parser,
        _add_openapi_parser,
        _add_projection_parser,
    ):
        add(commands)
    args = parser.parse_args(argv)
    code: int = args.handler(args)
    return code


if __name__ == "__main__":
    # The server runs its jobs this way (``vecbench.jobs``) and stops them with SIGTERM. End then
    # as after Ctrl+C, so that a half-written dataset is removed.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(main())
