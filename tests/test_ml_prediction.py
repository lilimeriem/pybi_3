import numpy as np
import pandas as pd
import pytest

from core import ml_engine
from modules.ml import _prediction_frame


def _artifact():
    frame = pd.DataFrame({"amount": np.arange(60, dtype=float), "segment": ["a", "b"] * 30,
                          "target": ["no", "yes"] * 30})
    trained = ml_engine.train_supervised(frame, problem="classification", target="target",
        features=["amount", "segment"], algorithm="Logistic Regression", random_state=9)
    return {"model": trained["model"], "features": ["amount", "segment"], "feature_dtypes": {"amount": "float64", "segment": "object"}, "problem": "classification"}


def test_prediction_accepts_unseen_categories_and_returns_probabilities():
    output = _prediction_frame(_artifact(), pd.DataFrame({"amount": [2.0, 10.0], "segment": ["new segment", None]}))
    assert len(output) == 2
    assert "Prediction" in output
    assert len([c for c in output if c.startswith("Probability:")]) == 2


def test_prediction_validates_features_and_numeric_input():
    artifact = _artifact()
    with pytest.raises(ValueError, match="missing"):
        _prediction_frame(artifact, pd.DataFrame({"amount": [1.0]}))
    with pytest.raises(ValueError, match="non-numeric"):
        _prediction_frame(artifact, pd.DataFrame({"amount": ["bad"], "segment": ["a"]}))
