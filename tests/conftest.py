import pytest


@pytest.fixture(autouse=True)
def isolate_local_storage(tmp_path, monkeypatch):
    """Keep AppTest settings and saved projects out of the user's local database."""
    monkeypatch.setenv("PYBI_STORAGE_PATH", str(tmp_path / "pybi-test.sqlite3"))
