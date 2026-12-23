"""``vecbench advise``: run the sweep on a stored dataset, or read a result, and print advice."""

from pathlib import Path

import pytest

from vecbench.bench import sweep_for
from vecbench.cli import main
from vecbench.datasets import make_dataset
from vecbench.results import load_result
from vecbench.store import Manifest, Source, write_dataset

PRIVATE = Source(kind="qdrant", origin="http://private-host:6333/collections/secret", public=False)


def _store(root: Path, name: str, n_base: int = 200) -> Manifest:
    data = make_dataset(n_base=n_base, n_queries=10, dim=6, n_clusters=4, spread=0.5, seed=5)
    return write_dataset(root, name, data.base, data.queries, source=PRIVATE)


def test_advise_measures_a_stored_dataset_and_prints_both_answers(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = _store(tmp_path, "docs")

    code = main(["advise", "--dataset", "docs", "--data-dir", str(tmp_path)])

    assert code == 0
    result = load_result(tmp_path / ".advice" / "docs.json")
    assert result.config == sweep_for(manifest)
    out = capsys.readouterr().out
    # 200 vectors are searched in microseconds, so exact search is the best choice.
    assert "Best overall: exact search" in out
    assert "Best fast index: " in out
    assert "recall@10" in out
    assert "10 queries" in out
    assert "The recall is an average: one query can lose more" in out
    assert "private-host" not in out


def test_advise_reads_an_existing_result_without_a_run(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["advise", "--result", "results/glove-100.json"])

    assert code == 0
    out = capsys.readouterr().out
    assert "Best fast index: HNSW M=32 efC=200, efSearch 512" in out
    assert "Best overall: the fast index" in out


def test_advise_uses_the_recall_target(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["advise", "--result", "results/glove-100.json", "--target-recall", "0.99"])

    assert code == 0
    assert "Best fast index: IVF nlist=1024, nprobe 256" in capsys.readouterr().out


def test_advise_says_when_no_fast_index_reaches_the_target(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = main(["advise", "--result", "results/glove-100.json", "--target-recall", "1"])

    assert code == 0
    out = capsys.readouterr().out
    assert "Best fast index: none" in out
    assert "Best overall: exact search" in out


@pytest.mark.parametrize("target", ["0", "1.01", "-1", "nan", "high"])
def test_advise_rejects_a_recall_target_outside_0_to_1(
    target: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["advise", "--result", "results/glove-100.json", f"--target-recall={target}"])

    assert stopped.value.code == 2
    assert "above 0 and at most 1" in capsys.readouterr().err


def test_advise_needs_a_dataset_or_a_result(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["advise"])

    assert stopped.value.code == 2


def test_advise_on_a_missing_dataset_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["advise", "--dataset", "absent", "--data-dir", str(tmp_path)]) == 2
    assert "no stored dataset 'absent'" in capsys.readouterr().err


def test_advise_on_a_dataset_too_small_for_ivf_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _store(tmp_path, "few", n_base=30)

    assert main(["advise", "--dataset", "few", "--data-dir", str(tmp_path)]) == 2
    assert "at least 39" in capsys.readouterr().err
    assert not (tmp_path / ".advice").exists()


@pytest.mark.parametrize("content", [None, "{}"], ids=["missing", "invalid"])
def test_advise_on_an_unusable_result_file_exits_2(
    tmp_path: Path, content: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "result.json"
    if content is not None:
        path.write_text(content)

    assert main(["advise", "--result", str(path)]) == 2
    assert "cannot read the result" in capsys.readouterr().err
