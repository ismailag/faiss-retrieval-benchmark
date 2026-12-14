import math
from typing import Any

import numpy as np
import pytest

from vecbench.datasets import make_dataset

ARGS: dict[str, Any] = {
    "n_base": 500,
    "n_queries": 20,
    "dim": 16,
    "n_clusters": 5,
    "spread": 0.2,
    "seed": 7,
}


def test_make_dataset_is_deterministic() -> None:
    a = make_dataset(**ARGS)
    b = make_dataset(**ARGS)

    assert a.base.tobytes() == b.base.tobytes()
    assert a.queries.tobytes() == b.queries.tobytes()
    assert a.base_clusters.tobytes() == b.base_clusters.tobytes()


def test_make_dataset_seed_changes_output() -> None:
    a = make_dataset(**ARGS)
    b = make_dataset(**{**ARGS, "seed": 8})

    assert not np.array_equal(a.base, b.base)
    assert not np.array_equal(a.queries, b.queries)


def test_base_does_not_depend_on_query_count() -> None:
    few = make_dataset(**{**ARGS, "n_queries": 5})
    many = make_dataset(**{**ARGS, "n_queries": 50})

    assert np.array_equal(few.base, many.base)
    assert np.array_equal(few.queries, many.queries[:5])


def test_make_dataset_shapes_and_dtype() -> None:
    data = make_dataset(**ARGS)

    assert data.base.shape == (500, 16)
    assert data.queries.shape == (20, 16)
    assert data.base.dtype == np.float32
    assert data.queries.dtype == np.float32
    assert data.base_clusters.shape == (500,)
    assert data.base_clusters.dtype == np.int64
    assert data.base_clusters.min() >= 0
    assert data.base_clusters.max() < 5
    assert data.base.flags.c_contiguous
    assert data.queries.flags.c_contiguous


def test_queries_are_not_copies_of_base_points() -> None:
    data = make_dataset(**ARGS)

    base_rows = {row.tobytes() for row in data.base}
    assert not any(q.tobytes() in base_rows for q in data.queries)


def test_points_are_closer_to_their_own_cluster() -> None:
    data = make_dataset(**{**ARGS, "spread": 0.1})
    means = np.stack([data.base[data.base_clusters == c].mean(axis=0) for c in range(5)])

    dist = np.linalg.norm(data.base[:, None, :] - means[None, :, :], axis=2)

    assert np.array_equal(dist.argmin(axis=1), data.base_clusters)


def test_zero_queries_is_allowed() -> None:
    data = make_dataset(**{**ARGS, "n_queries": 0})

    assert data.queries.shape == (0, 16)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_base", 0),
        ("n_queries", -1),
        ("dim", 0),
        ("n_clusters", 0),
        ("spread", 0.0),
        ("spread", -0.1),
        ("spread", math.nan),
        ("spread", math.inf),
    ],
)
def test_make_dataset_rejects_invalid_args(field: str, value: float) -> None:
    with pytest.raises(ValueError, match=field):
        make_dataset(**{**ARGS, field: value})
