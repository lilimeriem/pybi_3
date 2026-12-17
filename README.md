# PyBI Studio

PyBI Studio is a local-first business intelligence workspace built with Python, pandas, scikit-learn, Plotly, and Streamlit. It imports user-provided CSV and Excel files and includes data exploration, data quality, cleaning, dashboards, machine learning, scenario analysis, local AI chat, and report exports.

## Run locally

Use Python 3.10 or newer. On Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app opens in a browser at Streamlit's local address. No bundled sample datasets are loaded; start at **Import Data** and upload a CSV or XLSX file.

## Features

- **Import and explore:** CSV/XLSX parsing, sheet selection, decimal/separator detection, filters, sorting, summaries, and exports.
- **Quality and preparation:** quality overview, missingness, duplicates, outliers, validation, statistical analysis, cleaning and transformation previews, protected original data, undo/redo, and an operation audit.
- **Dashboard builder:** chart recommendations, a broad Plotly chart library, KPI/table/text blocks, flexible layout spans, multiple simultaneous category/numeric/date/search filters, save/load, and HTML/JSON export.
- **Machine learning:** an organized workspace for classification, regression and clustering; leakage-safe pipelines, model comparison, manual parameters and optional grid/randomized tuning, random or chronological holdouts, CV, imbalance-aware metrics, PCA/t-SNE, permutation importance, saved pipelines, and single-record/active/uploaded-data prediction.
- **What-If Simulator:** copy-based scenarios, validated formulas, KPI comparisons, and saved scenario configurations.
- **Ask PyBI:** organized conversation workspace with dataset context, suggested prompts, visible computed evidence, saved conversations, and optional local Ollama explanations. Ollama is not required for deterministic answers or other features.
- **Reports:** generate a complete report in one step with the configured local Ollama model, including detailed executive summary, dataset description, section-by-section interpretation, conclusion and evidence-linked recommendations. Edit every paragraph, add/remove/reorder sections, edit tables, choose and insert dataset charts (histograms, pie/bar charts, scatter plots, box plots and correlation heatmaps), and see changes in the live preview. Export the final edited report to HTML, PDF, Excel, TXT or CSV-ZIP. PDF pages use a print-friendly neutral palette and chart image fallback.
- **Settings and Help:** persistent local preferences, saved-object management, a compact workflow-based Help Center (Getting Started, Data Preparation, Analysis, Additional Tools and Troubleshooting), and light/dark themes.

## Ollama (optional)

Install and run Ollama separately, then choose its URL and an installed model in **Settings**. The default endpoint is `http://localhost:11434`.

```powershell
ollama pull qwen2.5:3b
```

Ask PyBI's deterministic statistics and findings work without Ollama. Only the chat request sends a bounded conversational context to the configured Ollama service. Do not send sensitive data to a remote Ollama endpoint unless you intend to.

## Local persistence and dataset handling

Preferences, saved dashboard/scenario/report definitions, and operation audit entries are stored in a local SQLite database at `storage/pybi.sqlite3` by default. Set `PYBI_STORAGE_PATH` to choose another database path. Uploaded data and chat content are not written to this database. Trained model artifacts are saved under `storage/models/` when explicitly saved from the ML page.

Each upload gets a fresh workspace identity. The original dataframe is held separately from the active working copy; data operations work on the active copy. Undo/redo snapshots are capped by step count and memory use. Dataset switches clear dataset-specific results and widget state while keeping app preferences.

## Tests

```powershell
python -m pytest -q
```

The suite covers data import and integrity, state reset and cache scoping, cleaning/quality behavior, dashboard and scenario engines, ML evaluation and prediction, Ask PyBI context and offline rendering, report formats, settings persistence, and Streamlit page rendering. The project includes engine, storage, ML, report, state-lifecycle and Streamlit page tests. Run `python -m pytest -q` after installing `requirements.txt` and `pytest`. A previous project verification is recorded in `PROGRESS.md`; rerun the suite in the target Windows environment after UI changes. UI tests can take several minutes.

## Current feature boundaries

This is an actively developed BI workspace, not a full replacement for a mature commercial BI or AutoML product. Dashboard ordering uses controls rather than drag-and-drop, and there is no chart selection cross-filter across components. ML does not yet include SHAP, learning curves, decision-threshold controls, feature selection, or full manual parameter coverage for every estimator. t-SNE is exploratory and capped at 5,000 rows. Report HTML includes interactive charts; PDF renders supported charts as images. TXT preserves narrative and table data, while chart visuals are represented by chart descriptions. Full browser visual QA across screen sizes remains outstanding.
