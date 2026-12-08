"""Allocation policy thresholds and the evaluation metric helper."""

import importlib

import numpy as np
import pytest

pytest.importorskip("xgboost")
batch = importlib.import_module("01_batch")
pricing = importlib.import_module("04_pricing")


def test_policy_thresholds():
    p = np.array([0.0, 0.30, 0.31, 0.55, 0.56, 1.0])
    n = pricing.policy_n(p, np.full(len(p), 100))
    assert n.tolist() == [25, 25, 10, 10, 2, 2]


def test_policy_respects_task_cap_and_floor():
    n = pricing.policy_n(np.array([0.1, 0.1, 0.9]), np.array([8, 0, 100]))
    assert n.tolist() == [8, 1, 2]


def test_metrics_perfect_and_baseline():
    y = np.array([0, 0, 1, 1])
    m = batch.metrics(y, y.astype(float), y.mean())
    assert m["roc_auc"] == 1.0 and m["brier"] == 0.0
    assert m["brier_baseline"] == pytest.approx(0.25)


def test_model_pipelines_fit_on_synthetic_frame():
    rng = np.random.default_rng(0)
    import pandas as pd
    n = 200
    df = pd.DataFrame({c: rng.normal(size=n) for c in batch.NUMERIC})
    df["gender"] = rng.choice(["Female", "Male", None], size=n)
    df["task_type"] = rng.choice(["text-audio", "text-text"], size=n)
    y = (df["prior_complete_rate"] + rng.normal(scale=0.5, size=n) > 0).astype(int).values
    X = batch.make_X(df)
    for name, pipe in batch.models(spw=1.0).items():
        pipe.fit(X, y)
        p = pipe.predict_proba(X)[:, 1]
        assert p.shape == (n,) and np.all((p >= 0) & (p <= 1)), name
