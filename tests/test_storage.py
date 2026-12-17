import pytest

from core import storage


def test_preferences_and_saved_objects_are_persistent_and_explicit(tmp_path, monkeypatch):
    monkeypatch.setenv("PYBI_STORAGE_PATH", str(tmp_path / "db.sqlite3"))
    assert storage.get_preferences({"theme": "light"})["theme"] == "light"
    storage.set_preference("theme", "dark")
    assert storage.get_preferences()["theme"] == "dark"
    oid = storage.save_object("dashboard", "Sales", {"components": []}, "fp-a")
    assert storage.get_object("dashboard", "Sales")["id"] == oid
    with pytest.raises(FileExistsError): storage.save_object("dashboard", "Sales", {"components": [1]}, "fp-a")
    storage.save_object("dashboard", "Sales", {"components": [2]}, "fp-b", update=True)
    assert storage.get_object("dashboard", "Sales")["payload"]["components"] == [2]
    storage.rename_object("dashboard", "Sales", "Sales v2")
    assert storage.get_object("dashboard", "Sales v2")["fingerprint"] == "fp-b"
    storage.delete_object("dashboard", "Sales v2")
    assert storage.get_object("dashboard", "Sales v2") is None
    storage.append_operation_log("fp-a",{"operation":"clean","params":{"count":3}})
    assert storage.get_operation_log("fp-a")[0]["operation"]=="clean"
