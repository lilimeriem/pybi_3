import numpy as np
import pandas as pd
import pytest
import warnings

from core import ml_engine as ml


def test_classification_pipeline_metrics_and_train_only_preprocessing():
    n = 120
    df = pd.DataFrame({"signal": np.arange(n, dtype=float), "category": ["low", "high"] * (n // 2)})
    df["target"] = np.where(df["signal"] > 60, "yes", "no")
    df.loc[5, "signal"] = np.nan
    result = ml.train_supervised(df, problem="classification", target="target", features=["signal", "category"],
        algorithm="Logistic Regression", test_size=.2, random_state=11, cv=3)
    assert set(result["evaluation"].index) >= {"Accuracy", "Balanced accuracy", "F1 (macro)"}
    assert result["train_rows"] == len(result["train_indices"]) and result["test_rows"] == len(result["test_indices"])
    assert not set(result["train_indices"]) & set(result["test_indices"])
    assert result["cv"] and "accuracy" in result["cv"]
    # Median-impute then scale is fitted to training rows only, not the held-out set.
    train_median = df.loc[result["train_indices"], "signal"].median()
    filled_train = df.loc[result["train_indices"], "signal"].fillna(train_median)
    expected_mean = filled_train.mean()
    fitted_mean = result["model"].named_steps["preprocess"].named_transformers_["numeric"].named_steps["scale"].mean_[0]
    assert fitted_mean == pytest.approx(expected_mean)


def test_regression_metrics_predictions_and_invalid_task_inputs():
    df = pd.DataFrame({"x": np.arange(50, dtype=float), "group": ["a", "b"] * 25})
    df["y"] = 3 * df["x"] + 5
    result = ml.train_supervised(df, problem="regression", target="y", features=["x", "group"], algorithm="Linear Regression", cv=3)
    assert result["evaluation"].loc["RMSE", "Value"] < 1e-8
    assert set(result["predictions"].columns) == {"Actual", "Predicted"}
    with pytest.raises(ValueError, match="cannot also"):
        ml.train_supervised(df, problem="regression", target="y", features=["y"], algorithm="Ridge")
    with pytest.raises(ValueError, match="numeric"):
        ml.train_supervised(df, problem="regression", target="group", features=["x"], algorithm="Ridge")


def test_clustering_profiles_and_validates_inputs():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"a": np.r_[rng.normal(-2, .2, 30), rng.normal(2, .2, 30)], "b": np.r_[rng.normal(-2, .2, 30), rng.normal(2, .2, 30)]})
    result = ml.cluster(df, ["a", "b"], n_clusters=2)
    assert len(result["labels"]) == len(df) and "Silhouette score" in result["metrics"]
    assert result["embedding"].shape[1] == 3
    with pytest.raises(ValueError, match="numeric"):
        ml.cluster(df.assign(category="x"), ["category"])


def test_tuning_and_comparison_use_consistent_holdout():
    df = pd.DataFrame({"x": np.arange(90, dtype=float)})
    df["target"] = np.where(df["x"] > 44, "yes", "no")
    tuned = ml.train_supervised(df, problem="classification", target="target", features=["x"], algorithm="Logistic Regression", cv=3, tune=True)
    assert tuned["tuning"]["best_params"]["model__C"] in (.1, 1., 10.)
    compared = ml.compare_supervised(df, problem="classification", target="target", features=["x"], algorithms=["Logistic Regression", "Decision Tree"], random_state=7)
    assert compared["ranking_metric"] == "F1 (macro)" and len(compared["table"]) == 2
    assert compared["results"]["Logistic Regression"]["test_indices"] == compared["results"]["Decision Tree"]["test_indices"]


def test_clustering_methods_and_dimensionality_reduction():
    rng = np.random.default_rng(19)
    df = pd.DataFrame({"x":np.r_[rng.normal(-2,.2,30),rng.normal(2,.2,30)],"y":np.r_[rng.normal(-2,.2,30),rng.normal(2,.2,30)]})
    for algorithm in ("K-Means", "Hierarchical", "Gaussian Mixture", "DBSCAN"):
        result = ml.cluster(df, ["x", "y"], 2, algorithm=algorithm)
        assert result["algorithm"] == algorithm and len(result["cluster_sizes"])
    pca = ml.reduce_dimensions(df, ["x", "y"])
    assert pca["embedding"].shape == (len(df), 2) and len(pca["explained_variance_ratio"]) == 2
    tsne = ml.reduce_dimensions(df, ["x", "y"], method="t-SNE", random_state=7)
    assert tsne["method"]=="t-SNE" and tsne["embedding"].shape==(len(df),2) and tsne["explained_variance_ratio"] is None


def test_chronological_holdout_never_trains_on_future_rows():
    dates = pd.date_range("2024-01-01", periods=100)
    df = pd.DataFrame({"date": dates, "x":np.arange(100,dtype=float), "target":np.arange(100,dtype=float)*2})
    result = ml.train_supervised(df, problem="regression", target="target", features=["x"], algorithm="Linear Regression", test_size=.2, split_method="time", time_column="date", cv=3)
    assert max(result["train_indices"]) < min(result["test_indices"])
    assert result["split_method"] == "time" and result["cv"]
    assert ml.recommend_problem(df["target"])[0] == "regression"


def test_manual_hyperparameters_imbalance_handling_and_permutation_importance():
    n=100
    df=pd.DataFrame({"signal":np.arange(n,dtype=float),"noise":np.random.default_rng(12).normal(size=n),
                     "target":["rare" if i<15 else "common" for i in range(n)]})
    result=ml.train_supervised(df,problem="classification",target="target",features=["signal","noise"],
        algorithm="Logistic Regression",class_weight="balanced",model_params={"C":.5},permutation_repeats=3,random_state=8)
    assert result["model"].named_steps["model"].class_weight=="balanced"
    assert result["model"].named_steps["model"].C==.5
    assert "Matthews correlation coefficient" in result["evaluation"].index
    assert "Specificity (macro) every-class-vs-rest" in result["evaluation"].index
    assert set(result["permutation_importance"]["Feature"])=={"signal","noise"}


def test_randomized_search_avoids_warning_when_grid_has_fewer_than_ten_options():
    df=pd.DataFrame({"x":np.arange(90,dtype=float)})
    df["target"]=np.where(df["x"]>44,"yes","no")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result=ml.train_supervised(df,problem="classification",target="target",features=["x"],
            algorithm="Logistic Regression",cv=3,tune=True,search_method="randomized")
    assert result["tuning"]["method"]=="randomized"
    assert not any("total space of parameters" in str(w.message) for w in caught)
