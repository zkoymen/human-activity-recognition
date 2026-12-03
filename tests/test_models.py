"""Tests for the model zoo, the pipeline contract and the metric helpers."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from src.config import SEED
from src.evaluate import summarise
from src.models import (
    DISPLAY_NAMES,
    MODEL_NAMES,
    PARAM_GRIDS,
    make_model,
    make_pipeline,
)


@pytest.fixture(scope="module")
def small_data():
    """A tiny separable problem: two classes, three informative columns."""
    rng = np.random.default_rng(SEED)
    features = rng.normal(size=(120, 6))
    target = np.where(features[:, 0] + features[:, 2] > 0, 1, 2)
    return features, target


def test_every_model_has_a_display_name():
    assert set(MODEL_NAMES) == set(DISPLAY_NAMES)


def test_every_model_has_a_grid_that_matches_its_step_name():
    for name in MODEL_NAMES:
        pipeline = make_model(name)
        assert "model" in pipeline.named_steps
        for parameter in PARAM_GRIDS[name]:
            assert parameter.startswith("model__"), parameter


def test_pipeline_order_is_scaler_then_optional_selector_then_model():
    pipeline = make_model("svc")
    assert isinstance(pipeline, Pipeline)
    assert list(pipeline.named_steps) == ["scaler", "model"]

    from sklearn.feature_selection import SelectKBest

    with_selector = make_pipeline(make_model("logreg").steps[-1][1], SelectKBest(k=3))
    assert list(with_selector.named_steps) == ["scaler", "selector", "model"]


def test_default_svc_does_not_estimate_probabilities():
    """Probability estimation triples the fit time, so it must be opt-in."""
    assert make_model("svc").named_steps["model"].probability is False
    assert make_model("svc", probability=True).named_steps["model"].probability is True


def test_models_fit_and_predict_on_a_tiny_problem(small_data):
    features, target = small_data
    for name in MODEL_NAMES:
        predictions = make_model(name).fit(features, target).predict(features)
        assert predictions.shape == target.shape
        assert set(np.unique(predictions)).issubset({1, 2})


def test_random_forest_is_reproducible(small_data):
    features, target = small_data
    first = make_model("random_forest").fit(features, target).predict(features)
    second = make_model("random_forest").fit(features, target).predict(features)
    assert np.array_equal(first, second)


def test_summarise_reports_the_expected_columns(small_data):
    _, target = small_data
    row = summarise(target, target, "svc", fit_seconds=1.0)
    assert row["accuracy"] == 1.0
    assert row["macro_f1"] == 1.0
    assert row["model"] == "svc"
    assert row["model_label"] == DISPLAY_NAMES["svc"]
    assert sum(key.startswith("recall_") for key in row) == 6


def test_summarise_handles_an_absent_class_without_dividing_by_zero(small_data):
    _, target = small_data
    prediction = np.ones_like(target)
    row = summarise(target, prediction, "knn")
    assert 0.0 < row["accuracy"] < 1.0
    assert row["macro_f1"] < 1.0
