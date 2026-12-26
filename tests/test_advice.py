"""The index advisor on hand-made benchmark results: one test per rule."""

from datetime import UTC, datetime
from pathlib import Path

import pytest

from vecbench.advice import EXACT_IS_FAST_ENOUGH_US, advise
from vecbench.bench import PRESETS, run_benchmark, sweep_for
from vecbench.results import (
    BenchConfig,
    BenchmarkResult,
    IndexResult,
    LatencyResult,
    Measured,
    SearchCase,
    SyntheticDataset,
    load_result,
)
from vecbench.search import HnswParams, IvfParams
from vecbench.store import Manifest, Source

SLOW_EXACT = 30_000.0
"""An exact p50 latency in µs that is over the advisor's limit."""


def _case(setting: int | None, kind: str, recall: float, p50: float, spread: float) -> SearchCase:
    latency = Measured.of([p50 - spread, p50, p50, p50, p50 + spread])
    return SearchCase(
        ef_search=setting if kind == "hnsw" else None,
        nprobe=setting if kind == "ivf" else None,
        recall_at_k=Measured.of([recall] * 5),
        missing_ids=Measured.of([0.0] * 5),
        latency_us=LatencyResult(mean=latency, p50=latency, p95=latency, p99=latency),
        qps=Measured.of([1e6 / p50] * 5),
        distance_computations_per_query=None if kind == "flat" else Measured.of([120.0] * 5),
    )


def _index(
    params: HnswParams | IvfParams | None,
    *cases: tuple[int | None, float, float],
    size: float = 2e6,
    build: float = 1.0,
    spread: float = 1.0,
) -> IndexResult:
    """Each case is (efSearch or nprobe, recall, median p50 in µs); its range is ± ``spread``."""
    kind = "flat" if params is None else params.kind
    seconds = Measured.of([build] * 5)
    return IndexResult(
        label="Flat (exact)" if params is None else str(params),
        kind=kind,
        hnsw=params if isinstance(params, HnswParams) else None,
        ivf=params if isinstance(params, IvfParams) else None,
        train_seconds=seconds if kind == "ivf" else None,
        add_seconds=seconds,
        build_seconds=seconds,
        size_bytes=Measured.of([size] * 5),
        searches=[_case(s, kind, recall, p50, spread) for s, recall, p50 in cases],
    )


def _flat(p50: float) -> IndexResult:
    return _index(None, (None, 1.0, p50))


SMALL, LARGE = HnswParams(m=16, ef_construction=40), HnswParams(m=32, ef_construction=200)
CELLS = IvfParams(nlist=16)


@pytest.fixture(scope="module")
def measured() -> BenchmarkResult:
    """A real tiny run: the parts of a result that the advice only copies."""
    config = BenchConfig(
        preset="test",
        dataset=SyntheticDataset(n_base=200, n_queries=10, dim=8, n_clusters=2, spread=0.5, seed=1),
        k=10,
        runs=5,
        hnsw=[SMALL],
        ef_search=[10],
        ivf=[CELLS],
        nprobe=[1],
        build_threads=1,
        search_threads=1,
    )
    return run_benchmark(config)


def _with(measured: BenchmarkResult, *indexes: IndexResult) -> BenchmarkResult:
    return measured.model_copy(update={"indexes": list(indexes)})


# --- the best fast index ------------------------------------------------------------------


def test_the_fastest_setting_at_the_recall_target_wins(measured: BenchmarkResult) -> None:
    result = _with(
        measured,
        _flat(SLOW_EXACT),
        _index(SMALL, (10, 0.80, 50), (64, 0.96, 120), (256, 0.99, 400)),
        _index(CELLS, (1, 0.60, 40), (8, 0.97, 300)),
    )

    advice = advise(result, 0.95)

    assert advice.fast is not None
    assert (advice.fast.hnsw, advice.fast.ef_search) == (SMALL, 64)
    assert advice.fast.recall_at_k.median == 0.96
    assert advice.fast.p50_us.median == 120


def test_the_target_changes_the_answer(measured: BenchmarkResult) -> None:
    result = _with(
        measured,
        _flat(SLOW_EXACT),
        _index(SMALL, (10, 0.90, 50), (64, 0.96, 120)),
        _index(CELLS, (8, 0.99, 300)),
    )

    chosen = [advise(result, target).fast for target in (0.90, 0.95, 0.99)]

    assert [(c.kind, c.ef_search, c.nprobe) for c in chosen if c is not None] == [
        ("hnsw", 10, None),  # a recall equal to the target reaches it
        ("hnsw", 64, None),
        ("ivf", None, 8),
    ]


def test_equally_fast_settings_go_to_the_smaller_index(measured: BenchmarkResult) -> None:
    result = _with(
        measured,
        _flat(SLOW_EXACT),
        _index(LARGE, (64, 0.99, 100), size=5e6, spread=10),
        _index(CELLS, (8, 0.96, 115), size=2e6, build=9.0, spread=10),
        _index(SMALL, (64, 0.96, 130), size=1e6, spread=9),  # 121 to 139: measurably slower
    )

    advice = advise(result, 0.95)

    assert advice.fast is not None
    assert advice.fast.ivf == CELLS
    assert "1 other setting" in advice.fast_reason


def test_equally_small_and_fast_settings_go_to_the_shorter_build(
    measured: BenchmarkResult,
) -> None:
    slow_build = HnswParams(m=16, ef_construction=200)
    result = _with(
        measured,
        _flat(SLOW_EXACT),
        _index(slow_build, (64, 0.99, 100), build=8.0, spread=10),
        _index(SMALL, (64, 0.96, 105), build=2.0, spread=10),
    )

    advice = advise(result, 0.95)

    assert advice.fast is not None
    assert advice.fast.hnsw == SMALL


def test_no_setting_at_the_target_leaves_exact_search(measured: BenchmarkResult) -> None:
    result = _with(measured, _flat(SLOW_EXACT), _index(SMALL, (10, 0.80, 50)))

    advice = advise(result, 0.95)

    assert advice.fast is None
    assert advice.best == "exact"
    assert "No HNSW or IVF setting" in advice.fast_reason
    assert "recall@10 0.95" in advice.fast_reason


# --- the best index overall ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("exact_us", "best"),
    [(EXACT_IS_FAST_ENOUGH_US, "exact"), (EXACT_IS_FAST_ENOUGH_US + 1, "fast")],
)
def test_exact_search_wins_while_it_is_fast_enough(
    measured: BenchmarkResult, exact_us: float, best: str
) -> None:
    result = _with(measured, _flat(exact_us), _index(SMALL, (64, 0.96, 120)))

    assert advise(result, 0.95).best == best


def test_a_fast_index_that_is_not_measurably_faster_does_not_win(
    measured: BenchmarkResult,
) -> None:
    result = _with(
        measured, _flat(SLOW_EXACT), _index(SMALL, (64, 0.96, SLOW_EXACT - 50), spread=100)
    )

    advice = advise(result, 0.95)

    assert advice.fast is not None
    assert advice.best == "exact"
    assert "not measurably faster" in advice.best_reason


def test_the_reasons_hold_the_measured_numbers(measured: BenchmarkResult) -> None:
    result = _with(
        measured,
        _flat(SLOW_EXACT),
        _index(SMALL, (64, 0.962, 120), size=3.5e6, build=2.0, spread=5),
    )

    advice = advise(result, 0.95)

    for part in (
        "recall@10 0.962 on average over 10 queries (target 0.95)",
        "120 (115\N{EN DASH}125) µs",
        "250\N{MULTIPLICATION SIGN} lower",
        "3.5 MB",
        "2.0 s",
    ):
        assert part in advice.fast_reason
    assert "120 distances per query instead of 200" in advice.fast_reason
    assert "30.0 ms" in advice.best_reason
    assert (advice.k, advice.n_base, advice.n_queries, advice.dim) == (10, 200, 10, 8)
    assert advice.exact.recall_at_k.median == 1.0


def test_a_very_fast_exact_search_is_not_said_to_take_no_time(measured: BenchmarkResult) -> None:
    result = _with(measured, _flat(40), _index(SMALL, (64, 0.99, 30)))

    reason = advise(result, 0.95).best_reason

    assert "less than 0.1 ms" in reason
    assert "0.0 ms" not in reason


def test_the_published_glove_result_gives_the_setting_the_results_name() -> None:
    result = load_result(Path("results/glove-100.json"))

    advice = advise(result, 0.95)

    assert advice.fast is not None
    assert (advice.fast.hnsw, advice.fast.ef_search) == (HnswParams(32, 200), 512)
    assert advice.best == "fast"


# --- the sweep ----------------------------------------------------------------------------


def _manifest(n_base: int) -> Manifest:
    return Manifest(
        name="docs",
        source=Source(kind="file", origin="docs.npy", public=False),
        query_split="held_out",
        split_seed=0,
        sha256="0" * 64,
        n_base=n_base,
        n_queries=200,
        dim=8,
        dropped_zero_base=0,
        dropped_zero_queries=0,
        duplicate_base_rows=0,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    ("n_base", "nlist", "nprobe"),
    [
        (39, [1], [1]),
        (1_000, [4, 16], [1, 2, 4]),
        (2_993, [16, 64], [1, 2, 4, 8, 16]),
        (100_000, [256, 1024], [1, 2, 4, 8, 16, 32, 64, 128, 256]),
        (1_183_514, [1024, 4096], [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]),
    ],
)
def test_the_sweep_fits_the_number_of_vectors(
    n_base: int, nlist: list[int], nprobe: list[int]
) -> None:
    config = sweep_for(_manifest(n_base))

    assert [p.nlist for p in config.ivf] == nlist
    assert config.nprobe == nprobe
    assert config.hnsw == PRESETS["full"].hnsw
    assert config.ef_search == [10, 16, 32, 64, 128, 256, 512]
    assert (config.dataset.n_base, config.dataset.n_queries) == (n_base, 200)
    assert max(nlist) * 39 <= n_base


def test_the_sweep_uses_the_cells_of_the_published_presets() -> None:
    for preset in ("full", "glove-100"):
        published = PRESETS[preset]
        assert sweep_for(_manifest(published.dataset.n_base)).ivf == published.ivf


def test_a_dataset_too_small_for_ivf_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 39"):
        sweep_for(_manifest(38))
