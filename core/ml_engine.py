"""Leakage-safe supervised learning and bounded unsupervised analysis."""
from __future__ import annotations
import numpy as np
import pandas as pd
import time
import math
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold, KFold, TimeSeriesSplit, GridSearchCV, RandomizedSearchCV
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, average_precision_score, log_loss,
    mean_absolute_error, mean_squared_error, r2_score, explained_variance_score, median_absolute_error, matthews_corrcoef)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, ExtraTreesClassifier, ExtraTreesRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC, SVR
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from core.data_profiler import parse_dates

CLASSIFIERS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=0),
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=0, n_jobs=-1),
    "Extra Trees": ExtraTreesClassifier(n_estimators=150, random_state=0, n_jobs=-1),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Support Vector Machine": SVC(probability=True, random_state=0),
    "Naive Bayes": GaussianNB(),
    "Gradient Boosting": GradientBoostingClassifier(random_state=0),
}
REGRESSORS = {
    "Linear Regression": LinearRegression(), "Ridge": Ridge(),
    "Decision Tree": DecisionTreeRegressor(random_state=0),
    "Random Forest": RandomForestRegressor(n_estimators=150, random_state=0, n_jobs=-1),
    "Extra Trees": ExtraTreesRegressor(n_estimators=150, random_state=0, n_jobs=-1),
    "Lasso": Lasso(max_iter=5000), "Elastic Net": ElasticNet(max_iter=5000),
    "K-Nearest Neighbors": KNeighborsRegressor(n_neighbors=5), "Support Vector Machine": SVR(),
    "Gradient Boosting": GradientBoostingRegressor(random_state=0),
}

PARAMETER_GRIDS = {
    "Logistic Regression": {"model__C": [0.1, 1.0, 10.0]},
    "Decision Tree": {"model__max_depth": [None, 4, 8, 16], "model__min_samples_leaf": [1, 3, 8]},
    "Random Forest": {"model__n_estimators": [100, 200], "model__max_depth": [None, 8, 16], "model__min_samples_leaf": [1, 3]},
    "Extra Trees": {"model__n_estimators": [100, 200], "model__max_depth": [None, 8, 16], "model__min_samples_leaf": [1, 3]},
    "K-Nearest Neighbors": {"model__n_neighbors": [3, 5, 9, 15]},
    "Ridge": {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
    "Lasso": {"model__alpha": [0.001, 0.01, 0.1, 1.0]},
    "Elastic Net": {"model__alpha": [0.01, 0.1, 1.0], "model__l1_ratio": [0.2, 0.5, 0.8]},
    "Gradient Boosting": {"model__n_estimators": [75, 150], "model__learning_rate": [0.03, 0.1], "model__max_depth": [2, 3]},
}


def recommend_problem(target):
    """Suggest a task from target shape; the caller must let the user choose."""
    values = target.dropna()
    threshold = min(20, max(5, int(len(values) * .1)))
    if pd.api.types.is_numeric_dtype(values) and values.nunique() > threshold:
        return "regression", "Numeric target with many distinct values; regression is a reasonable starting point."
    return "classification", "Target has a manageable number of distinct values; classification is a reasonable starting point."

def _preprocessor(X):
    nums = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cats = [c for c in X.columns if c not in nums]
    blocks = []
    if nums: blocks.append(("numeric", Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", StandardScaler())]), nums))
    if cats: blocks.append(("categorical", Pipeline([("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)), ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=2))]), cats))
    if not blocks: raise ValueError("Select at least one usable feature.")
    return ColumnTransformer(blocks, remainder="drop", verbose_feature_names_out=False)

def _clean_frame(df, features, target=None):
    if not features: raise ValueError("Select at least one feature.")
    missing = [c for c in features + ([target] if target else []) if c not in df.columns]
    if missing: raise ValueError("Columns not found: " + ", ".join(map(str, missing)))
    if target in features: raise ValueError("The target cannot also be an input feature.")
    X = df[features].copy()
    for c in X.select_dtypes(include=["number"]).columns: X[c] = X[c].replace([np.inf, -np.inf], np.nan)
    if target is None: return X, df.index
    y = df[target].copy(); valid = y.notna()
    if pd.api.types.is_numeric_dtype(y): valid &= np.isfinite(pd.to_numeric(y, errors="coerce"))
    return X.loc[valid], y.loc[valid]

def train_supervised(df, *, problem, target, features, algorithm, test_size=.2, random_state=42, cv=0, tune=False, search_method="grid", n_iter=10, split_method="random", time_column=None, class_weight=None, permutation_repeats=0, model_params=None):
    if problem not in ("classification", "regression"): raise ValueError("Choose classification or regression explicitly.")
    if not .1 <= float(test_size) <= .5: raise ValueError("Test size must be between 10% and 50%.")
    X, y = _clean_frame(df, list(features), target)
    excluded_time_rows = 0
    if split_method == "time":
        if not time_column or time_column not in df.columns: raise ValueError("Choose an existing date/time column for chronological splitting.")
        dates = df.loc[X.index, time_column]
        if not pd.api.types.is_datetime64_any_dtype(dates): dates = parse_dates(dates)[0]
        valid = dates.notna(); excluded_time_rows = int((~valid).sum())
        X, y, dates = X.loc[valid], y.loc[valid], dates.loc[valid]
        order = np.argsort(dates.to_numpy(), kind="stable")
        X, y = X.iloc[order], y.iloc[order]
    elif split_method != "random": raise ValueError("Choose random or chronological splitting.")
    if len(X) < 10: raise ValueError("At least 10 rows with a known target are needed.")
    if problem == "classification":
        counts = y.value_counts()
        if len(counts) < 2: raise ValueError("Classification needs at least two target classes.")
        if counts.min() < 2: raise ValueError("Each class needs at least two rows for a safe train/test split.")
        estimator = CLASSIFIERS.get(algorithm)
        if estimator is None: raise ValueError("Choose a supported classification model.")
        if isinstance(estimator, GaussianNB) and any(not pd.api.types.is_numeric_dtype(X[c]) for c in X.columns):
            raise ValueError("Naive Bayes in this workspace requires numeric input features.")
        stratify = y if split_method == "random" else None
        if class_weight not in (None, "balanced"):
            raise ValueError("Classification class weight must be None or 'balanced'.")
        if class_weight == "balanced" and "class_weight" in estimator.get_params(deep=False):
            estimator = clone(estimator).set_params(class_weight="balanced")
    else:
        if not pd.api.types.is_numeric_dtype(y): raise ValueError("Regression target must be numeric.")
        if y.nunique() < 2: raise ValueError("Regression target must have at least two distinct values.")
        estimator = REGRESSORS.get(algorithm)
        if estimator is None: raise ValueError("Choose a supported regression model.")
        stratify = None
    model_params=model_params or {}
    allowed={"C","alpha","l1_ratio","max_depth","min_samples_leaf","n_estimators","n_neighbors","learning_rate","kernel"}
    if any(k not in allowed for k in model_params): raise ValueError("One or more manual hyperparameters are not supported.")
    valid_params=estimator.get_params(deep=False)
    if any(k not in valid_params for k in model_params): raise ValueError(f"Manual parameters are not supported by {algorithm}.")
    if model_params: estimator=clone(estimator).set_params(**model_params)
    n_test = int(np.ceil(len(X) * float(test_size)))
    if n_test < 2 or len(X) - n_test < 2 or (stratify is not None and (n_test < y.nunique() or len(X) - n_test < y.nunique())):
        raise ValueError("The selected split is too small for the available target values.")
    if split_method == "time":
        xtr, xte, ytr, yte = X.iloc[:-n_test], X.iloc[-n_test:], y.iloc[:-n_test], y.iloc[-n_test:]
        if problem == "classification" and ytr.nunique() < 2: raise ValueError("The chronological training period must contain at least two target classes.")
    else: xtr, xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)
    # Imputation, scaling and category encoding are all fitted inside each training fold.
    estimator = clone(estimator)
    if isinstance(estimator, (KNeighborsClassifier,KNeighborsRegressor)): estimator.set_params(n_neighbors=min(estimator.n_neighbors, len(xtr)))
    model = Pipeline([("preprocess", _preprocessor(xtr)), ("model", estimator)])
    started = time.perf_counter()
    search_result = None
    if tune:
        if cv not in (3, 5): raise ValueError("Enable 3-fold or 5-fold cross-validation before tuning.")
        param_grid = PARAMETER_GRIDS.get(algorithm)
        if not param_grid: raise ValueError(f"No safe tuning grid is configured for {algorithm}.")
        if "model__n_neighbors" in param_grid:
            param_grid = {**param_grid, "model__n_neighbors": [n for n in param_grid["model__n_neighbors"] if n < max(2, len(xtr) // cv)]}
            if not param_grid["model__n_neighbors"]: param_grid["model__n_neighbors"] = [max(1, len(xtr) // cv - 1)]
        if split_method == "time":
            if len(xtr) < cv + 2: raise ValueError(f"At least {cv+2} training rows are needed for time-series cross-validation.")
            split, scoring = TimeSeriesSplit(n_splits=cv), "f1_weighted" if problem == "classification" else "neg_root_mean_squared_error"
        elif problem == "classification":
            if ytr.value_counts().min() < cv: raise ValueError(f"Each class needs at least {cv} training rows for tuning.")
            split, scoring = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state), "f1_weighted"
        else: split, scoring = KFold(n_splits=cv, shuffle=True, random_state=random_state), "neg_root_mean_squared_error"
        if search_method == "randomized":
            space_size=math.prod(len(values) for values in param_grid.values())
            iteration_count=max(1,min(int(n_iter),30,space_size))
            search = RandomizedSearchCV(model, param_grid, n_iter=iteration_count, scoring=scoring, cv=split, random_state=random_state, n_jobs=1, refit=True)
        elif search_method == "grid":
            search = GridSearchCV(model, param_grid, scoring=scoring, cv=split, n_jobs=1, refit=True)
        else: raise ValueError("Choose grid or randomized search.")
        search.fit(xtr, ytr); model = search.best_estimator_
        search_result = {"best_params": search.best_params_, "best_score": float(search.best_score_), "method": search_method, "cv_results": pd.DataFrame(search.cv_results_)}
    else: model.fit(xtr, ytr)
    training_seconds = time.perf_counter() - started
    pred = model.predict(xte)
    result = {"problem": problem, "algorithm": algorithm, "target": target, "features": list(features), "model": model,
        "train_rows": len(xtr), "test_rows": len(xte), "excluded_target_missing": len(df)-len(X)-excluded_time_rows, "excluded_time_missing":excluded_time_rows, "random_state": random_state, "split_method":split_method,
        "train_indices": xtr.index.tolist(), "test_indices": xte.index.tolist(), "training_seconds": training_seconds, "tuning": search_result,
        "predictions": pd.DataFrame({"Actual": yte, "Predicted": pred}, index=yte.index), "cv": None, "feature_importance": None}
    if problem == "classification":
        labels = list(model.named_steps["model"].classes_)
        metrics = {"Accuracy": accuracy_score(yte, pred), "Balanced accuracy": balanced_accuracy_score(yte, pred),
            "Precision (weighted)": precision_score(yte, pred, average="weighted", zero_division=0),
            "Recall (weighted)": recall_score(yte, pred, average="weighted", zero_division=0),
            "F1 (weighted)": f1_score(yte, pred, average="weighted", zero_division=0), "F1 (macro)": f1_score(yte, pred, average="macro", zero_division=0)}
        metrics["Matthews correlation coefficient"] = matthews_corrcoef(yte, pred)
        cm = confusion_matrix(yte, pred, labels=labels)
        specificity = []
        for i in range(len(labels)):
            tp = cm[i, i]; fn = cm[i, :].sum() - tp; fp = cm[:, i].sum() - tp
            tn = cm.sum() - tp - fn - fp
            if tn + fp: specificity.append(tn / (tn + fp))
        if specificity: metrics["Specificity (macro) every-class-vs-rest"] = float(np.mean(specificity))
        probs = model.predict_proba(xte) if hasattr(model, "predict_proba") else None
        if probs is not None:
            try: metrics["ROC AUC" if len(labels)==2 else "ROC AUC (OVR)"] = roc_auc_score(yte, probs, multi_class="raise" if len(labels)==2 else "ovr", labels=labels)
            except ValueError: pass
            if len(labels)==2:
                try: metrics["PR AUC"] = average_precision_score(yte, probs[:, 1], pos_label=labels[1])
                except ValueError: pass
            try: metrics["Log loss"] = log_loss(yte, probs, labels=labels)
            except ValueError: pass
        result.update({"evaluation": pd.DataFrame({"Value": metrics}),
            "confusion": pd.DataFrame(confusion_matrix(yte, pred, labels=labels), index=[f"Actual: {x}" for x in labels], columns=[f"Predicted: {x}" for x in labels]),
            "classification_report": pd.DataFrame(classification_report(yte, pred, output_dict=True, zero_division=0)).T,
            "classes": labels, "probabilities": probs})
    else:
        err = yte.to_numpy(dtype=float) - np.asarray(pred, dtype=float); mse = mean_squared_error(yte, pred)
        metrics = {"MAE": mean_absolute_error(yte, pred), "MSE": mse, "RMSE": np.sqrt(mse),
            "R²": r2_score(yte, pred), "Explained variance": explained_variance_score(yte, pred), "Median absolute error": median_absolute_error(yte, pred)}
        if (pd.to_numeric(yte) != 0).all(): metrics["MAPE (%)"] = float(np.mean(np.abs(err / yte.to_numpy(dtype=float))) * 100)
        result.update({"evaluation": pd.DataFrame({"Value": metrics}), "residuals": pd.DataFrame({"Actual": yte, "Predicted": pred, "Residual": err}, index=yte.index)})
    if cv:
        if cv not in (3, 5): raise ValueError("Cross-validation folds must be 3, 5, or disabled.")
        if len(xtr) < cv * 2: raise ValueError(f"At least {cv*2} training rows are needed for {cv}-fold validation.")
        if split_method == "time":
            if len(xtr) < cv + 2: raise ValueError(f"At least {cv+2} training rows are needed for time-series cross-validation.")
            split, scoring = TimeSeriesSplit(n_splits=cv), "f1_weighted" if problem == "classification" else "neg_root_mean_squared_error"
        elif problem == "classification":
            if ytr.value_counts().min() < cv: raise ValueError(f"Each class needs at least {cv} training rows for stratified cross-validation.")
            split, scoring = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state), ["accuracy", "balanced_accuracy", "f1_weighted"]
        else:
            split, scoring = KFold(n_splits=cv, shuffle=True, random_state=random_state), ["neg_mean_absolute_error", "neg_root_mean_squared_error", "r2"]
        scores = cross_validate(model, xtr, ytr, cv=split, scoring=scoring, n_jobs=1, error_score="raise")
        result["cv"] = {k.removeprefix("test_"): (float(np.mean(v)), float(np.std(v))) for k,v in scores.items() if k.startswith("test_")}
    try:
        fitted = model.named_steps["model"]
        values = (fitted.feature_importances_ if hasattr(fitted, "feature_importances_") else
                  (np.abs(np.asarray(fitted.coef_)).mean(axis=0) if np.asarray(fitted.coef_).ndim > 1 else np.abs(fitted.coef_)) if hasattr(fitted, "coef_") else None)
        names = model.named_steps["preprocess"].get_feature_names_out()
        if values is not None and len(names) == len(values): result["feature_importance"] = pd.DataFrame({"Feature": names, "Importance": values}).sort_values("Importance", ascending=False).reset_index(drop=True)
    except (AttributeError, ValueError): pass
    if permutation_repeats:
        if not 1 <= int(permutation_repeats) <= 10: raise ValueError("Permutation repeats must be between 1 and 10.")
        scoring = "f1_macro" if problem == "classification" else "neg_root_mean_squared_error"
        perm = permutation_importance(model, xte, yte, n_repeats=int(permutation_repeats), random_state=random_state, scoring=scoring, n_jobs=1)
        result["permutation_importance"] = pd.DataFrame({"Feature": list(features), "Importance": perm.importances_mean,
            "Importance std": perm.importances_std}).sort_values("Importance", ascending=False).reset_index(drop=True)
    return result


def compare_supervised(df, *, problem, target, features, algorithms, test_size=.2, random_state=42, cv=0, split_method="random", time_column=None):
    """Train selected candidates on the same deterministic holdout and return comparable scores."""
    if not algorithms: raise ValueError("Select at least one model to compare.")
    rows, results = [], {}
    for algorithm in dict.fromkeys(algorithms):
        result = train_supervised(df, problem=problem, target=target, features=features, algorithm=algorithm,
                                  test_size=test_size, random_state=random_state, cv=cv, split_method=split_method, time_column=time_column)
        results[algorithm] = result
        row = {"Model": algorithm, "Training seconds": result["training_seconds"]}
        row.update(result["evaluation"]["Value"].to_dict())
        if result.get("cv"):
            for metric, (mean, sd) in result["cv"].items(): row[f"CV {metric} mean"] = mean; row[f"CV {metric} SD"] = sd
        rows.append(row)
    metric = "F1 (macro)" if problem == "classification" else "RMSE"
    scores = pd.DataFrame(rows).sort_values(metric, ascending=problem == "regression", kind="stable")
    return {"table": scores.reset_index(drop=True), "results": results, "ranking_metric": metric}


def cluster(df, features, n_clusters=3, random_state=42, max_rows=50000, algorithm="K-Means", eps=.5, min_samples=5):
    if not features: raise ValueError("Select at least one numeric feature.")
    if any(c not in df.columns for c in features): raise ValueError("One or more selected features no longer exist.")
    if any(not pd.api.types.is_numeric_dtype(df[c]) for c in features): raise ValueError("Clustering currently requires numeric features.")
    X = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.loc[X.notna().any(axis=1)]
    if len(X) < max(10, int(n_clusters)+1): raise ValueError("Too few usable rows for clustering.")
    max_rows = min(max_rows, {"Hierarchical":5000,"DBSCAN":10000,"Gaussian Mixture":20000}.get(algorithm,max_rows))
    sampled = len(X) > max_rows
    if sampled:
        ix = np.sort(np.random.default_rng(random_state).choice(len(X), max_rows, replace=False)); X = X.iloc[ix]
    if algorithm in {"K-Means", "Hierarchical", "DBSCAN", "Gaussian Mixture"} and not 2 <= int(n_clusters) < len(X) and algorithm != "DBSCAN":
        raise ValueError("Choose 2 through one fewer than the usable row count.")
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(imputer.fit_transform(X))
    if algorithm == "K-Means":
        estimator = KMeans(n_clusters=int(n_clusters), random_state=random_state, n_init=10); labels = estimator.fit_predict(matrix)
    elif algorithm == "Hierarchical":
        estimator = AgglomerativeClustering(n_clusters=int(n_clusters)); labels = estimator.fit_predict(matrix)
    elif algorithm == "DBSCAN":
        estimator = DBSCAN(eps=float(eps), min_samples=int(min_samples)); labels = estimator.fit_predict(matrix)
    elif algorithm == "Gaussian Mixture":
        estimator = GaussianMixture(n_components=int(n_clusters), random_state=random_state, reg_covar=1e-6); estimator.fit(matrix); labels = estimator.predict(matrix)
    else: raise ValueError("Choose K-Means, Hierarchical, DBSCAN, or Gaussian Mixture.")
    unique = np.unique(labels); cluster_ids = [label for label in unique if label != -1]
    metrics = {"Clusters": int(len(cluster_ids)), "Rows analyzed": len(X)}
    if -1 in unique: metrics["Noise rows"] = int(np.sum(labels == -1))
    sizes = pd.Series(labels).value_counts().sort_index()
    if len(unique) > 1: metrics["Smallest cluster"] = int(sizes.min())
    if len(cluster_ids) > 1 and len(cluster_ids) < len(labels):
        keep = labels != -1
        metrics.update({"Silhouette score": float(silhouette_score(matrix[keep], labels[keep])),
            "Davies-Bouldin index": float(davies_bouldin_score(matrix[keep], labels[keep])),
            "Calinski-Harabasz score": float(calinski_harabasz_score(matrix[keep], labels[keep]))})
    coords = PCA(n_components=2, random_state=random_state).fit_transform(matrix) if matrix.shape[1] > 1 else np.column_stack([matrix[:,0], np.zeros(len(matrix))])
    label_series = pd.Series(labels, index=X.index, name="Cluster")
    return {"model": {"imputer": imputer, "scaler": scaler, "estimator": estimator}, "labels": label_series, "metrics": metrics,
        "cluster_sizes": sizes.rename_axis("Cluster").rename("Rows").reset_index(), "embedding": pd.DataFrame({"Component 1": coords[:,0], "Component 2": coords[:,1], "Cluster": labels.astype(str)}), "sampled": sampled, "algorithm": algorithm}


def reduce_dimensions(df, features, method="PCA", random_state=42, max_rows=50000):
    if not features or any(c not in df.columns for c in features): raise ValueError("Choose existing numeric features.")
    if any(not pd.api.types.is_numeric_dtype(df[c]) for c in features): raise ValueError("Dimensionality reduction currently requires numeric features.")
    if len(features) < 2: raise ValueError("PCA needs at least two numeric features.")
    X = df[features].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = X.loc[X.notna().any(axis=1)]
    if len(X) < 3: raise ValueError("At least three usable rows are required.")
    if method not in ("PCA","t-SNE"): raise ValueError("Choose PCA or t-SNE for dimensionality reduction.")
    cap=min(max_rows,5000) if method=="t-SNE" else max_rows
    sampled = len(X) > cap
    if sampled:
        idx = np.sort(np.random.default_rng(random_state).choice(len(X), cap, replace=False)); X = X.iloc[idx]
    matrix = StandardScaler().fit_transform(SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(X))
    if method == "PCA":
        model = PCA(n_components=2, random_state=random_state); coords = model.fit_transform(matrix); explained = model.explained_variance_ratio_.tolist()
    else:
        if len(matrix)<4: raise ValueError("t-SNE needs at least four usable rows.")
        perplexity=min(30.0,max(2.0,(len(matrix)-1)/3))
        model=TSNE(n_components=2,random_state=random_state,init="pca",learning_rate="auto",perplexity=perplexity)
        coords=model.fit_transform(matrix); explained=None
    return {"embedding": pd.DataFrame({"Component 1":coords[:,0], "Component 2":coords[:,1]}, index=X.index), "explained_variance_ratio":explained, "sampled":sampled,"method":method}
