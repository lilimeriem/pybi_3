
"""Central configuration: navigation, themes, defaults."""
APP_NAME = "PyBI Studio"
DEFAULT_OLLAMA_URL = "http://localhost:11434"   # Ollama's real default port
CANDIDATE_OLLAMA_URLS = ["http://localhost:11434", "http://localhost:8501"]  # 8501 = Streamlit's default
DEFAULT_MODEL = "qwen2.5:3b"

# (key, label, material icon, phase in which the page is implemented)
NAV_ITEMS = [
    ("overview", "Overview", "dashboard", 2),
    ("import", "Data Import", "upload_file", 2),

    ("explorer", "Data Explorer", "manage_search", 2),
    ("quality", "Data Quality", "verified", 3),
    ("cleaning", "Cleaning & Transforming", "cleaning_services", 3),
    ("visualization", "Data Visualization", "bar_chart", 4),
    ("ml", "Machine Learning & Evaluation", "psychology", 5),
    ("whatif", "What-If Simulator", "tune", 7),
    ("ask", "Ask PyBI", "forum", 8),
    ("reports", "Reports & Export", "description", 8),
    ("settings", "Settings", "settings", 1),
    ("help", "Help", "help", 1),
]

# Sidebar sections
NAV_GROUPS = [
    ("Workspace", ["overview", "import", "explorer"]),
    ("Data preprocessing", ["quality", "cleaning"]),
    ("Analytics", ["visualization", "ml"]),
    ("Intelligence", ["whatif", "ask"]),
    ("Output", ["reports"]),
    ("System", ["settings", "help"]),
]

PAGE_DESC = {
    "overview": "A summary of the active dataset: size, types, quality and key figures.",
    "import": "Load a CSV or Excel file and check it before using it.",

    "explorer": "Browse, search, sort and filter your records and inspect any column.",
    "quality": "Diagnose missing values, duplicates, outliers, types and statistics. Nothing is changed here.",
    "cleaning": "Fix quality problems and prepare columns, with a preview before every change.",
    "visualization": "Build charts and your own dashboards from the active dataset.",
    "ml": "Train and compare models, then check how well they predict.",
    "whatif": "Change assumptions on a copy of your data and compare the results.",
    "ask": "Ask grounded questions about your dataset, with optional local AI explanations.",
    "reports": "Generate, edit and export a report.",
    "settings": "Appearance, local AI connection and defaults.",
    "help": "Short guides for each step of the workflow.",
}

THEMES = {
    "light": {
        "bg": "#FDF7FF",
        "sidebar": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface2": "#F8F1FF",
        "primary": "#4F376D",
        "secondary": "#7B43AD",
        "pink": "#6F235E",
        "text": "#1D1929",
        "heading": "#1D1929",
        "muted": "#4A454E",
        "border": "#CCC4CF",
        "success": "#1E7E5D",
        "warning": "#A66B14",
        "error": "#BA1A1A",
        "shadow": "0 2px 10px rgba(79, 55, 109, 0.04)",
        "active_bg": "#F1DBFF",
        "grid": "#EDE4FB",
        "input_bg": "#FFFFFF",
        "input_text": "#1D1929",
        "placeholder": "#7B757F",
        "button_bg": "#FFFFFF",
        "button_text": "#1D1929",
        "hover_bg": "#F8F1FF",
        "disabled_bg": "#EDE4FB",
        "disabled_text": "#4A454E",
    },
    "dark": {
        "bg": "#151120",
        "sidebar": "#100C1B",
        "surface": "#1D1929",
        "surface2": "#211D2D",
        "primary": "#D8BAFA",
        "secondary": "#DEB7FF",
        "pink": "#FFADE4",
        "text": "#E7DFF5",
        "heading": "#E7DFF5",
        "muted": "#CCC4CF",
        "border": "#4A454E",
        "success": "#65C9A3",
        "warning": "#E6B36D",
        "error": "#FFB4AB",
        "shadow": "0 2px 12px rgba(0, 0, 0, 0.28)",
        "active_bg": "#3C245A",
        "grid": "#2C2838",
        "input_bg": "#1D1929",
        "input_text": "#E7DFF5",
        "placeholder": "#958E99",
        "button_bg": "#1D1929",
        "button_text": "#E7DFF5",
        "hover_bg": "#211D2D",
        "disabled_bg": "#2C2838",
        "disabled_text": "#958E99",
    },
}

