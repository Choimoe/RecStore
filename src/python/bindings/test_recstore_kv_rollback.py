"""Failure rollback contracts for fused missing-row initialization."""

import numpy as np
import pytest

import _recstore_kv

DIM = 4


def _engine(path):
    return _recstore_kv.LocalIndexedKV(
        capacity=8,
        embedding_dim=DIM,
        index_type="DRAM_PET_HASH",
        value_path=str(path),
        allocator_capacity=4 << 20,
        num_threads=1,
    )


def _lookup(engine, ids, initializer):
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    rows = np.full(ids.size, -1, dtype=np.int64)
    values = np.full((ids.size, DIM), np.nan, dtype=np.float32)
    missing = np.full(ids.size, -1, dtype=np.int64)
    profile = engine.lookup_values_rows_init_missing_into_raw(
        ids.ctypes.data,
        ids.size,
        rows.ctypes.data,
        values.ctypes.data,
        missing.ctypes.data,
        initializer,
        True,
    )
    return rows, values, missing, profile


def test_initializer_failure_rolls_back_reserved_rows(tmp_path):
    engine = _engine(tmp_path / "engine")
    ids = np.array([42], dtype=np.int64)

    def fail(_count):
        raise RuntimeError("initializer failed")

    with pytest.raises(RuntimeError, match="initializer failed"):
        _lookup(engine, ids, fail)

    stats = engine.storage_stats()
    assert stats["stable_rows"] == 1
    assert stats["free_rows"] == 1
    assert engine.size() == 0

    rows, values, missing, profile = _lookup(
        engine,
        ids,
        lambda count: np.zeros((count, DIM), dtype=np.float32),
    )
    assert int(rows[0]) == 0
    assert int(missing[0]) == 0
    assert profile["missing_rows"] == 1
    np.testing.assert_array_equal(values, np.zeros((1, DIM), dtype=np.float32))
    assert engine.size() == 1
    assert engine.storage_stats()["free_rows"] == 0
