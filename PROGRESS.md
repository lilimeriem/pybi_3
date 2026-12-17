# PyBI Studio upgrade status

The Visualization, Machine Learning, and Reports modules have substantial working implementations. This project is not claimed to satisfy every item in the supplied specification yet; the remaining items and verification limits are listed below.

## Phase 1 — Foundation

- Dataset identity, workspace versioning, original upload retention, dataset-bound state buckets, and cache isolation are implemented in `core/data_manager.py` and `components/state.py`.
- Saved model artifacts use local storage, a SHA-256 integrity check, and a path boundary check. Saved dashboards and reports are configuration snapshots; they do not persist uploaded source data.
- Checkpoint: `PyBI_Phase_1_Audit_Foundation.zip`.

## Phase 2 — Visualization and dashboards

- Recommendations consider variable types, missingness, skew, cardinality, and associations.
- The chart engine includes distribution, categorical, relationship, composition, time-series, correlation, and diagnostic chart families. Chart builders validate required fields and bound point samples where appropriate.
- Dashboards support saved multiple configurations, compatibility messaging, notes/KPIs/tables/charts, component editing and ordering, layout spans, and up to three AND filters for category, numeric, date, and text search. Filters operate on a derived view and do not mutate workspace data.
- JSON and HTML exports are available. Chart interactions use Plotly's supported interaction toolbar.
- Checkpoint: `PyBI_Phase_2_Visualization.zip`.

## Phase 3 — Machine learning

- Supervised classifiers/regressors run through leakage-safe sklearn preprocessing pipelines. Random/stratified and chronological holdouts, K-fold/stratified/time-series CV, bounded manual parameters, grid/randomized tuning, and same-holdout model comparison are available.
- Classification and regression metrics are guarded by mathematical requirements. Classification includes balanced accuracy, macro/weighted metrics, MCC, per-class specificity, confusion matrices, and ROC/PR curves where probabilities and class counts permit. Regression includes residual and prediction views.
- Optional held-out permutation importance, conventional model importance/coefficients, clustering (K-Means, hierarchical, DBSCAN, Gaussian mixture), PCA/t-SNE, and prediction for one record, active data, or uploaded CSV/XLSX are implemented.
- Saved models include their preprocessing pipeline and metadata, and prediction validates required features, numeric values, unseen categories, artifact integrity, and dataset compatibility.
- Current Phase 3 verification: 8 ML engine and prediction tests passed in the focused ML run; the larger phase verification also passed (17 tests, below).
- Checkpoint: `PyBI_Phase_3_Machine_Learning.zip`.

## Phase 4 — Reports and exports

- Report templates select only available, actual dataset/model/dashboard analyses. Generated sections can cover profile, quality, missing values, duplicates, outlier screening, statistics, correlation, operation history, dashboard chart snapshots, model evaluation/comparison, held-out predictions, and permutation importance.
- The editor supports changing text and section order, hide/duplicate/delete, page breaks, undo/redo, table column visibility/labels/precision, chart title/palette/height, light/dark style, cover, optional validated PNG/JPEG logo, font, margins, headers/footers, save/update/rename/duplicate, reset to generated snapshot, and unsaved-change feedback.
- HTML exports interactive Plotly charts. Excel exports report tables. PDF exports formatted text/tables and indicates chart source data; PDF does not yet render Plotly charts as graphical images.
- Current focused verification: `17 passed, 1 warning` across ML engine, prediction, report engine, and `tests/test_new_ui_flows.py`. The warning is joblib's Windows physical-core detection fallback; it uses logical cores.
- Checkpoint: `PyBI_Phase_4_Reports.zip`.

## Phase 5 — Integrated verification

- Post-release dashboard fix: duplicate charts now receive unique Plotly and chart-data expander keys, fixing `StreamlitDuplicateElementId` when identical charts appear in the same dashboard. Randomized search caps iterations at the finite parameter-grid size, preventing the reported `n_iter` warnings when fewer than ten candidates exist.
- Regression coverage includes rendering two identical dashboard charts in one Streamlit run and randomized search over a three-choice parameter grid.
- The complete automated suite passed after these fixes: `168 passed, 1 warning` in 338.64 seconds.
- The warning is joblib reporting that Windows did not return a physical-core count; it falls back to logical cores.
- The focused phase checks and archive integrity checks also passed. A manual browser walkthrough at multiple viewport sizes has not been performed.
- Updated final checkpoint: `PyBI_Phase_5_Final_Integrated.zip`.

## Final audit updates (2026-12-14)

- Ask PyBI is now a persistent navigation page as well as a header quick action. Local AI availability is checked without making the page depend on Ollama; deterministic evidence, suggested questions, chat history, clear/new controls, and conversation save/load are available.
- Dashboard components receive stable unique IDs, including when duplicating or migrating older saved definitions. Recommendations are validated against active data before display, validation failures are shown, and recommendations already in the dashboard cannot be added again.
- The report workspace places its editor beside a live preview. The preview is built from the current edited report before matching export controls are rendered.
- Shared theme tokens now cover chat messages, forms, modal surfaces, tables, and narrow viewport spacing.
- Regression coverage was added for Ask PyBI with no dataset or Ollama connection; the navigation assertion now expects the persistent page.
- Verification: Python 3.14.2 `compileall` completed successfully for app, core, components, modules, report editor, and tests. The first pytest attempt hit a Windows permission error in the default temp directory; rerunning with a workspace-local `--basetemp` passed **169 tests, 21 warnings, in 158.75 seconds**. Warnings are dependency deprecations/future warnings (scikit-learn logistic `C`, pandas fillna typing, and `DatetimeIndex.weekday`). Manual browser testing remains outstanding.

## Remaining work / limitations

- Visualization has no true drag-and-drop dashboard editor, and chart-level cross-filtering/selection across components is not implemented. Some large-data views use explicit bounded samples; behavior depends on hardware.
- ML does not yet provide SHAP, learning/validation curves, decision-threshold controls, feature selection, complete manual parameter coverage for every estimator, or a saved-model standalone export format. t-SNE is capped at 5,000 points and is exploratory.
- Reports do not yet provide a full dashboard image snapshot, a dedicated conclusions/recommendations section, reliable autosave, or chart image rendering in PDF. PDF and HTML can therefore differ for charts.
- Full browser visual QA across screen sizes remains outstanding.


## Final UI/UX polish (2026-12-16)

- Used `pybi_raport_prefect` strictly as a reference; `pybi_codex` remains the main project and its report engine, saved-report storage, editor, undo/redo and preview behavior are retained.
- Reports: clarified the editor hierarchy, kept editor and live preview side by side, and added a distinct export-center workflow. HTML, PDF, Excel and a ZIP of visible report-table CSVs are generated together from the current edited snapshot; stale exports are not presented as current after edits. The CSV ZIP respects hidden sections and the editor's displayed-column/label settings.
- Machine Learning: reorganized the page into configuration, training, evaluation, comparison and saved-model/prediction areas. Advanced controls are grouped in an expander; prediction download and model-save actions sit with the evaluation results. Existing algorithms, prediction paths and engine calls are retained.
- Help Center: replaced the long topic selector/list with five compact workflow groups and searchable expandable guides, including import and Ollama troubleshooting.
- Theme: strengthened centralized theme-token styling for secondary, primary, form-submit, download and disabled buttons to improve light/dark contrast.
- Verification in this packaging environment: Python `compileall` completed successfully. 30 focused report, ML-engine, general-engine and storage tests passed. The full pytest suite could not be collected because Streamlit is not installed in this environment (`ModuleNotFoundError: streamlit`); this is an environment limitation, not a passing test result. Browser-based visual QA and actual HTML/PDF/Excel download interaction still need to be checked on the target Windows setup after dependencies are installed.
