"""Machine learning workspace with reproducible evaluation and safe UI boundaries."""
from __future__ import annotations
import hashlib, uuid
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from datetime import datetime
from components import state, tables, cards
from core import ml_engine as me, storage, data_manager as dm
from core.data_profiler import kind_of, suggested_conversion


def _k(name): return state.widget_key("ml", name, versioned=True)

def _manual_model_params(algorithm):
    """Expose bounded, model-specific controls; parameter names never come from user code."""
    params = {}
    if algorithm in ("Logistic Regression", "Support Vector Machine"):
        params["C"] = st.number_input("Regularization strength C", min_value=.001, max_value=100.0, value=1.0, step=.1, key=_k(f"manual_{algorithm}_C"))
    if algorithm in ("Ridge", "Lasso", "Elastic Net"):
        params["alpha"] = st.number_input("Regularization alpha", min_value=.0001, max_value=1000.0, value=1.0, step=.1, key=_k(f"manual_{algorithm}_alpha"))
    if algorithm == "Elastic Net":
        params["l1_ratio"] = st.slider("L1 ratio", 0.0, 1.0, .5, .05, key=_k("manual_elastic_l1_ratio"))
    if algorithm in ("Decision Tree", "Random Forest", "Extra Trees", "Gradient Boosting"):
        depth = st.selectbox("Maximum tree depth", ["Unlimited", 4, 8, 16, 32], key=_k(f"manual_{algorithm}_depth"))
        params["max_depth"] = None if depth == "Unlimited" else int(depth)
        if algorithm != "Decision Tree":
            params["n_estimators"] = st.slider("Number of trees", 50, 500, 150, 50, key=_k(f"manual_{algorithm}_estimators"))
        if algorithm in ("Decision Tree", "Random Forest", "Extra Trees"):
            params["min_samples_leaf"] = st.slider("Minimum samples per leaf", 1, 20, 1, key=_k(f"manual_{algorithm}_leaf"))
    if algorithm in ("K-Nearest Neighbors", "K-Nearest Neighbors Regressor"):
        params["n_neighbors"] = st.slider("Neighbors", 1, 25, 5, key=_k(f"manual_{algorithm}_neighbors"))
    return {k: v for k, v in params.items() if k in ("C", "alpha", "l1_ratio", "max_depth", "min_samples_leaf", "n_estimators", "n_neighbors")}

def _show_supervised(result, ws):
    st.caption(f"{result['algorithm']} · {result['problem']} · {result['train_rows']:,} training rows · {result['test_rows']:,} held-out rows · seed {result['random_state']}")
    if result["excluded_target_missing"]: st.info(f"Excluded {result['excluded_target_missing']:,} rows with missing or invalid target values.")
    if result.get("excluded_time_missing"): st.info(f"Excluded {result['excluded_time_missing']:,} rows without a valid time value for the chronological split.")
    tables.render_table(result["evaluation"].reset_index(names="Metric").round(4))
    st.caption(f"Training time: {result['training_seconds']:.2f} seconds. Metrics are calculated on held-out rows.")
    if result.get("tuning"):
        st.markdown("#### Hyperparameter search")
        st.caption(f"{result['tuning']['method'].title()} search; best CV score: {result['tuning']['best_score']:.4g}")
        tables.render_table(pd.DataFrame([result["tuning"]["best_params"]]))
    if result.get("cv"):
        st.markdown("**Cross-validation on training rows only**")
        tables.render_table(pd.DataFrame([{"Metric": k, "Mean": v[0], "Standard deviation": v[1]} for k,v in result["cv"].items()]).round(4))
    if result["problem"] == "classification":
        st.markdown("#### Confusion matrix")
        fig = px.imshow(result["confusion"], text_auto=True, aspect="auto", color_continuous_scale="Purples")
        state.plot(fig)
        normalized = result["confusion"].div(result["confusion"].sum(axis=1).replace(0, np.nan), axis=0)
        st.markdown("#### Normalized confusion matrix (row proportions)")
        state.plot(px.imshow(normalized, text_auto=".2f", aspect="auto", zmin=0, zmax=1, color_continuous_scale="Blues"))
        if result.get("probabilities") is not None and len(result["classes"]) == 2:
            from sklearn.metrics import precision_recall_curve, roc_curve
            from sklearn.preprocessing import label_binarize
            actual = (result["predictions"]["Actual"].to_numpy() == result["classes"][1]).astype(int)
            fpr, tpr, _ = roc_curve(actual, result["probabilities"][:, 1])
            state.plot(px.line(pd.DataFrame({"False positive rate":fpr,"True positive rate":tpr}), x="False positive rate", y="True positive rate", title="Held-out ROC curve"))
            precision, recall, _ = precision_recall_curve(actual, result["probabilities"][:, 1])
            state.plot(px.line(pd.DataFrame({"Recall":recall,"Precision":precision}), x="Recall", y="Precision", title="Held-out precision-recall curve"))
        with st.expander("Classification report"): tables.render_table(result["classification_report"].round(4).reset_index(names="Class"))
    else:
        st.markdown("#### Actual vs predicted")
        fig = px.scatter(result["predictions"], x="Actual", y="Predicted", opacity=.75)
        vals = pd.concat([result["predictions"]["Actual"], result["predictions"]["Predicted"]]).dropna()
        if len(vals): fig.add_scatter(x=[vals.min(), vals.max()], y=[vals.min(), vals.max()], mode="lines", name="Perfect prediction")
        state.plot(fig)
        state.plot(px.histogram(result["residuals"], x="Residual", title="Held-out residuals"))
        state.plot(px.scatter(result["residuals"], x="Predicted", y="Residual", title="Residuals versus predicted"))
    if result.get("feature_importance") is not None:
        st.markdown("#### Model feature importance")
        st.caption("Importance is model-specific and does not show causation.")
        state.plot(px.bar(result["feature_importance"].head(20).sort_values("Importance"), x="Importance", y="Feature", orientation="h"))
        tables.render_table(result["feature_importance"].head(20).round(5))
    if result.get("permutation_importance") is not None:
        st.markdown("#### Held-out permutation importance")
        st.caption("Change in the selected evaluation score after shuffling one input on held-out data; this is predictive association, not causation.")
        state.plot(px.bar(result["permutation_importance"].head(20).sort_values("Importance"), x="Importance", y="Feature", orientation="h"))
        tables.render_table(result["permutation_importance"].head(20).round(5))
    st.markdown("#### Model actions")
    action_col, save_col = st.columns([1, 1.5], gap="large")
    with action_col:
        pred = result["predictions"].copy()
        st.download_button("Download held-out predictions", pred.to_csv(index=True).encode("utf-8"), "pybi_predictions.csv", "text/csv", key=_k("download_predictions"), use_container_width=True)
    with save_col:
        model_name = st.text_input("Save model as", key=_k("model_name"), placeholder="e.g. Churn baseline")
        save_clicked = st.button("Save model", key=_k("save_model"), disabled=not model_name.strip(), type="primary", use_container_width=True)
    if save_clicked:
        try:
            if storage.get_object("model", model_name.strip()): raise FileExistsError("A model with that name already exists. Choose a new name.")
            folder = storage.database_path().parent / "models"; folder.mkdir(parents=True, exist_ok=True)
            artifact_name = uuid.uuid4().hex + ".joblib"; path = folder / artifact_name
            artifact = {"model": result["model"], "problem": result["problem"], "target": result["target"], "features": result["features"],
                "feature_dtypes": {c: str(ws.df[c].dtype) for c in result["features"]}, "metrics": result["evaluation"].to_dict(), "fingerprint": ws.content_fingerprint,
                "workspace_version":ws.version,"algorithm":result["algorithm"],"trained_at":datetime.now().astimezone().isoformat(timespec="seconds"),
                "training_config":{"random_state":result["random_state"],"split_method":result.get("split_method","random"),"train_rows":result["train_rows"],"test_rows":result["test_rows"]}}
            joblib.dump(artifact, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            storage.save_object("model", model_name.strip(), {"artifact": artifact_name, "sha256": digest, **{k: artifact[k] for k in ("problem", "target", "features", "feature_dtypes", "metrics", "workspace_version","algorithm","trained_at","training_config")}}, ws.content_fingerprint)
            st.success("Model and preprocessing pipeline saved locally.")
        except (OSError, ValueError, FileExistsError) as exc: st.error(str(exc))


def _show_clustering(ws, bucket):
    nums = [c for c in ws.df.columns if pd.api.types.is_numeric_dtype(ws.df[c])]
    if not nums:
        st.info("Clustering and PCA need at least one numeric feature. Convert a column in Cleaning & Transformation first.")
        return
    mode = st.radio("Unsupervised method", ["Clustering", "Dimensionality reduction"], horizontal=True, key=_k("unsupervised_mode"))
    features = st.multiselect("Numeric features", nums, default=nums[:min(4, len(nums))], key=_k("cluster_features"))
    seed = st.number_input("Random seed", min_value=0, value=42, step=1, key=_k("cluster_seed"))
    if mode == "Dimensionality reduction":
        reduction_method=st.selectbox("Projection method",["PCA","t-SNE"],key=_k("reduction_method"))
        if st.button("Run projection", type="primary", key=_k("pca_run")):
            try: bucket["reduction"] = {"identity":ws.dataset_id,"version":ws.version,**me.reduce_dimensions(ws.df,features,method=reduction_method,random_state=int(seed))}
            except ValueError as exc: st.error(str(exc))
        result = bucket.get("reduction")
        if not result: return
        if result["identity"] != ws.dataset_id or result["version"] != ws.version: bucket.pop("reduction",None); st.info("The dataset changed. Run PCA again."); return
        if result.get("method")=="PCA":
            st.caption("PCA is a linear exploratory projection. Explained variance describes variance retained by each component.")
            st.write({"Component 1 variance":result["explained_variance_ratio"][0],"Component 2 variance":result["explained_variance_ratio"][1]})
        else: st.caption("t-SNE is a nonlinear exploratory map. Distances between separated groups are not directly comparable; this is not a significance test.")
        if result["sampled"]: st.caption(f"{result.get('method','PCA')} uses a reproducible sample capped at {5000 if result.get('method')=='t-SNE' else 50000:,} rows.")
        state.plot(px.scatter(result["embedding"],x="Component 1",y="Component 2",title=f"{result.get('method','PCA')} projection"))
        return
    algorithm = st.selectbox("Clustering algorithm", ["K-Means", "Hierarchical", "DBSCAN", "Gaussian Mixture"], key=_k("cluster_algorithm"))
    n = st.slider("Number of clusters / components", 2, 10, 3, key=_k("cluster_count")) if algorithm != "DBSCAN" else 0
    eps = st.number_input("DBSCAN neighborhood distance", min_value=.05, value=.5, step=.05, key=_k("dbscan_eps")) if algorithm == "DBSCAN" else .5
    min_samples = st.number_input("DBSCAN minimum neighbors", min_value=2, value=5, step=1, key=_k("dbscan_min_samples")) if algorithm == "DBSCAN" else 5
    cap = {"Hierarchical":"5,000", "DBSCAN":"10,000", "Gaussian Mixture":"20,000"}.get(algorithm, "50,000")
    st.caption(f"{algorithm} uses a reproducible sample capped at {cap} rows to bound memory and response time.")
    if st.button("Run clustering", type="primary", key=_k("cluster_run")):
        try: bucket["cluster"] = {"identity": ws.dataset_id, "version": ws.version, **me.cluster(ws.df, features, n or 2, int(seed), algorithm=algorithm, eps=eps, min_samples=min_samples)}
        except ValueError as exc: st.error(str(exc))
    result = bucket.get("cluster")
    if not result: return
    if result["identity"] != ws.dataset_id or result["version"] != ws.version:
        bucket.pop("cluster", None); st.info("The dataset changed. Run clustering again."); return
    st.caption("Clustering is exploratory; clusters are not automatically real-world classes.")
    tables.render_table(pd.DataFrame([result["metrics"]]).round(4))
    if result["sampled"]: st.caption("This algorithm used a reproducible sample capped at 50,000 rows; downloaded assignments cover that analyzed sample.")
    tables.render_table(result["cluster_sizes"])
    state.plot(px.scatter(result["embedding"], x="Component 1", y="Component 2", color="Cluster", title="Clusters in a 2D PCA view"))
    profile = ws.df.loc[result["labels"].index, features].assign(Cluster=result["labels"].astype(str)).groupby("Cluster").mean(numeric_only=True).reset_index()
    st.markdown("#### Cluster profiles"); tables.render_table(profile.round(3))
    assignments = pd.DataFrame({"Row": result["labels"].index, "Cluster": result["labels"].values})
    st.download_button("Download cluster assignments", assignments.to_csv(index=False).encode("utf-8"), "pybi_clusters.csv", "text/csv", key=_k("cluster_download"))


def _load_model_artifact(meta):
    folder=(storage.database_path().parent/"models").resolve()
    path=(folder/meta["payload"]["artifact"]).resolve()
    if path.parent!=folder: raise ValueError("Invalid saved model path.")
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=meta["payload"].get("sha256"): raise ValueError("Saved model failed its integrity check.")
    artifact=joblib.load(path)
    if not isinstance(artifact,dict) or "model" not in artifact or "features" not in artifact: raise ValueError("Saved model metadata is incomplete.")
    return artifact


def _prediction_frame(artifact, frame):
    features=list(artifact["features"])
    missing=[col for col in features if col not in frame.columns]
    if missing: raise ValueError("Required prediction features are missing: "+", ".join(map(str,missing)))
    X=frame[features].copy()
    dtypes=artifact.get("feature_dtypes",{})
    for col in features:
        if str(dtypes.get(col,"")).lower().startswith(("int","uint","float")):
            source=X[col];converted=pd.to_numeric(source,errors="coerce")
            invalid=source.notna() & converted.isna()
            if invalid.any(): raise ValueError(f"'{col}' contains {int(invalid.sum())} non-numeric values.")
            X[col]=converted.replace([np.inf,-np.inf],np.nan)
    model=artifact["model"]
    predictions=model.predict(X)
    result=pd.DataFrame({"Prediction":predictions},index=frame.index)
    if artifact.get("problem")=="classification" and hasattr(model,"predict_proba"):
        probabilities=model.predict_proba(X);classes=model.named_steps["model"].classes_
        result=pd.concat([result,pd.DataFrame({f"Probability: {label}":probabilities[:,i] for i,label in enumerate(classes)},index=frame.index)],axis=1)
    return result


def _saved_model_predictions(ws,bucket):
    models=storage.list_objects("model")
    if not models: return
    with st.expander("Saved models and predictions"):
        names=[obj["name"] for obj in models]
        chosen=st.selectbox("Saved model",names,key=_k("saved_model"))
        meta=storage.get_object("model",chosen)
        if meta is None: st.warning("This saved model is no longer available.");return
        payload=meta["payload"]
        st.caption(f"{payload.get('algorithm','Model')} · target {payload.get('target','unknown')} · trained {payload.get('trained_at','date not recorded')}")
        if meta["fingerprint"]!=ws.content_fingerprint: st.warning("This model was trained on different source data. Check feature meanings and validate predictions before use.")
        elif payload.get("workspace_version") not in (None,ws.version): st.warning("The working data changed after training. Predictions are not an evaluation of the changed data.")
        missing=[col for col in payload.get("features",[]) if col not in ws.df.columns]
        if missing: st.info("Active dataset prediction is unavailable because these features are missing: "+", ".join(missing))
        model_cache=bucket.get("model_cache")
        cache_id=(meta["id"],payload.get("sha256"))
        if not model_cache or model_cache.get("cache_id")!=cache_id:
            try: model_cache={"cache_id":cache_id,"artifact":_load_model_artifact(meta)};bucket["model_cache"]=model_cache
            except (OSError,ValueError,KeyError,TypeError) as exc: st.error(f"Could not load this model: {exc}");return
        artifact=model_cache["artifact"]
        if st.button("Predict active dataset",key=_k("predict_saved"),disabled=bool(missing)):
            try:
                changed=[c for c,d in payload.get("feature_dtypes",{}).items() if c in ws.df and str(ws.df[c].dtype)!=d]
                if changed: st.warning("Active feature types differ from training for: "+", ".join(changed))
                out=_prediction_frame(artifact,ws.df)
                bucket["active_predictions"]={"dataset_id":ws.dataset_id,"version":ws.version,"model_id":meta["id"],"data":out}
            except (ValueError,KeyError,TypeError) as exc: st.error(f"Prediction failed: {exc}")
        active=bucket.get("active_predictions")
        if active and active.get("dataset_id")==ws.dataset_id and active.get("version")==ws.version and active.get("model_id")==meta["id"]:
            st.markdown("**Predictions for the current working dataset**")
            tables.render_table(active["data"].head(100))
            st.download_button("Download active dataset predictions",active["data"].to_csv(index=True).encode("utf-8"),"pybi_model_predictions.csv","text/csv",key=_k("saved_pred_download"))

        st.markdown("### Predict one new record")
        row={}
        with st.form(_k("manual_prediction_form")):
            for col in artifact["features"]:
                dtype=str(artifact.get("feature_dtypes",{}).get(col,""))
                if dtype.lower().startswith(("int","uint","float")):
                    default=0.0
                    if col in ws.df:
                        values=pd.to_numeric(ws.df[col],errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
                        if len(values): default=float(values.median())
                    row[col]=st.number_input(col,value=default,key=_k(f"manual_value_{col}"))
                else: row[col]=st.text_input(col,key=_k(f"manual_value_{col}"),help="Unseen categories are accepted by the saved encoder; blank values use the saved imputer.")
            submitted=st.form_submit_button("Predict this record")
        if submitted:
            try:
                record={col:(value if value!="" else np.nan) for col,value in row.items()}
                output=_prediction_frame(artifact,pd.DataFrame([record]))
                bucket["manual_prediction"]={"model_id":meta["id"],"dataset_id":ws.dataset_id,"version":ws.version,"data":output}
            except (ValueError,KeyError,TypeError) as exc: st.error(f"Prediction failed: {exc}")
        manual=bucket.get("manual_prediction")
        if manual and manual.get("model_id")==meta["id"] and manual.get("dataset_id")==ws.dataset_id and manual.get("version")==ws.version:
            tables.render_table(manual["data"])

        st.markdown("### Predict from a separate dataset")
        upload=st.file_uploader("Upload CSV or XLSX prediction data",type=["csv","xlsx"],key=_k("prediction_upload"))
        if upload is not None:
            try:
                prediction_df,_=dm.read_table(upload.getvalue(),upload.name)
                absent=[col for col in artifact["features"] if col not in prediction_df.columns]
                if absent: st.error("Uploaded data is missing required features: "+", ".join(absent))
                else:
                    st.caption(f"Preview: {len(prediction_df):,} rows; extra columns will be ignored.")
                    tables.render_table(prediction_df[artifact["features"]].head(10))
                    if st.button("Predict uploaded rows",key=_k("predict_upload")):
                        output=_prediction_frame(artifact,prediction_df)
                        bucket["upload_predictions"]={"model_id":meta["id"],"dataset_id":ws.dataset_id,"version":ws.version,"data":output}
            except (OSError,ValueError,KeyError,TypeError) as exc: st.error(f"Could not read prediction data: {exc}")
        uploaded=bucket.get("upload_predictions")
        if uploaded and uploaded.get("model_id")==meta["id"] and uploaded.get("dataset_id")==ws.dataset_id and uploaded.get("version")==ws.version:
            st.markdown("**Predictions for uploaded rows**")
            tables.render_table(uploaded["data"].head(100))
            st.download_button("Download uploaded predictions",uploaded["data"].to_csv(index=True).encode("utf-8"),"pybi_uploaded_predictions.csv","text/csv",key=_k("upload_predictions_download"))


def render():
    ws = state.require()
    if ws is None:
        return
    bucket = state.dataset_state("ml")
    for key in ("supervised", "cluster", "reduction", "comparison"):
        result = bucket.get(key)
        if result and (result["identity"] != ws.dataset_id or result["version"] != ws.version):
            bucket.pop(key, None)

    st.markdown("Configure an analysis, train a model and review its results in one workspace.")
    saved_models = storage.list_objects("model")
    overview_cols = st.columns(3)
    overview_cols[0].metric("Rows", f"{len(ws.df):,}")
    overview_cols[1].metric("Features", f"{len(ws.df.columns):,}")
    overview_cols[2].metric("Saved models", f"{len(saved_models):,}")

    mode = st.radio("Learning task", ["Supervised learning", "Clustering"], horizontal=True, key=_k("mode"))
    if mode == "Clustering":
        with st.container(border=True):
            st.markdown("### Clustering and dimensionality reduction")
            _show_clustering(ws, bucket)
        with st.container(border=True):
            st.markdown("### Model management")
            if not saved_models:
                st.caption("Saved supervised models will appear here after you train and save one.")
            _saved_model_predictions(ws, bucket)
        return

    with st.container(border=True):
        st.markdown("### 1. Model configuration")
        task = st.selectbox("Problem type", ["classification", "regression"], key=_k("problem"))
        target = st.selectbox("Target (what the model predicts)", list(ws.df.columns), key=_k("target"))
        suggested_task, task_reason = me.recommend_problem(ws.df[target])
        st.caption(f"Suggested task: {suggested_task}. {task_reason} This is a suggestion only.")
        candidates = [c for c in ws.df.columns if c != target]
        features = st.multiselect("Input features", candidates, default=candidates, key=_k("features"))
        algorithms = list(me.CLASSIFIERS if task == "classification" else me.REGRESSORS)
        if task == "classification" and any(not pd.api.types.is_numeric_dtype(ws.df[c]) for c in features):
            algorithms = [a for a in algorithms if a != "Naive Bayes"]
        algorithm = st.selectbox("Algorithm", algorithms, key=_k("algorithm"))
        with st.expander("Advanced model parameters", expanded=False):
            model_params = _manual_model_params(algorithm)
            prefs = storage.get_preferences({"ml_test_size": .2, "ml_seed": 42, "ml_cv": 0})
            default_size = min(.5, max(.1, float(prefs["ml_test_size"])))
            c = st.columns(3)
            test = c[0].slider("Test data share", .1, .5, default_size, .05, key=_k("test_size"))
            seed = c[1].number_input("Random seed", min_value=0, value=max(0, int(prefs["ml_seed"])), step=1, key=_k("seed"))
            default_cv = int(prefs["ml_cv"]); default_cv = default_cv if default_cv in (0, 3, 5) else 0
            cv = c[2].selectbox("Cross-validation", [0, 3, 5], index=[0, 3, 5].index(default_cv), format_func=lambda v: "Off" if not v else f"{v}-fold", key=_k("cv"))
            date_columns = [col for col in ws.df.columns if kind_of(ws.df[col]) == "datetime" or suggested_conversion(ws.df[col]) == "datetime"]
            split_choices = ["Random stratified" if task == "classification" else "Random"] + (["Chronological"] if date_columns else [])
            split_choice = st.radio("Holdout strategy", split_choices, horizontal=True, key=_k("split_strategy"))
            split_method = "time" if split_choice == "Chronological" else "random"
            time_column = st.selectbox("Date/time column", date_columns, key=_k("time_column")) if split_method == "time" else None
            tune = st.checkbox("Tune supported model hyperparameters", key=_k("tune"))
            search_method = st.selectbox("Search method", ["grid", "randomized"], format_func=str.title, key=_k("search_method")) if tune else "grid"
            if tune and cv == 0:
                st.warning("Choose 3-fold or 5-fold cross-validation to enable tuning.")
            if task == "classification":
                st.caption("For imbalanced classes, review balanced accuracy, macro F1 and the confusion matrix—not accuracy alone.")
            can_balance = task == "classification" and "class_weight" in me.CLASSIFIERS[algorithm].get_params(deep=False)
            class_weight = st.selectbox("Class imbalance handling", ["None", "Balanced weights"] if can_balance else ["None"], key=_k(f"class_weight_{algorithm}")) if task == "classification" else "None"
            permutation_repeats = st.select_slider("Held-out permutation importance repeats", options=[0, 3, 5, 10], value=0, format_func=lambda v: "Off" if not v else str(v), key=_k("permutation_repeats"))

        st.markdown("### 2. Train model")
        st.caption("Preprocessing is fitted on training data only; held-out rows are reserved for evaluation.")
        train_clicked = st.button("Train and evaluate", type="primary", key=_k("train"), disabled=not features or (tune and cv == 0), use_container_width=True)
        if train_clicked:
            try:
                with st.spinner("Training and evaluating model…"):
                    bucket["supervised"] = {"identity": ws.dataset_id, "version": ws.version, **me.train_supervised(ws.df, problem=task, target=target, features=features, algorithm=algorithm, test_size=test, random_state=int(seed), cv=cv, tune=tune, search_method=search_method, split_method=split_method, time_column=time_column, class_weight="balanced" if class_weight == "Balanced weights" else None, permutation_repeats=int(permutation_repeats), model_params=model_params)}
                st.success("Model training and evaluation completed.")
            except (ValueError, TypeError, FloatingPointError) as exc:
                st.error(str(exc))

    result = bucket.get("supervised")
    if result and result.get("identity") == ws.dataset_id and result.get("version") == ws.version:
        with st.container(border=True):
            st.markdown("### 3. Evaluation results")
            _show_supervised(result, ws)

    with st.container(border=True):
        st.markdown("### 4. Model management")
        if not saved_models:
            st.caption("Saved models will appear here after you train and save one.")
        _saved_model_predictions(ws, bucket)
