import json

from lib import colab, decisions


def test_two_writers_keep_each_others_keys(tmp_path):
    p = str(tmp_path / "decisions.json")
    a, b = decisions.Decisions(p), decisions.Decisions(p)   # both loaded before either writes
    a.decide("x", 1, "ev", "nb1")
    b.decide("y", 2, "ev", "nb4")
    d = json.load(open(p))
    assert d["x"] == 1 and d["y"] == 2
    assert [e["key"] for e in d["_log"]] == ["x", "y"]
    assert b.data == d and b["x"] == 1   # in sync with the file


def test_version_helper(monkeypatch):
    """Restarts only when a loaded module differs from what pip installed; stops if pip missed a pin."""
    from importlib.metadata import version
    import numpy, pytest
    pins = {"numpy": version("numpy"), "pandas": version("pandas")}
    killed = []
    monkeypatch.setattr(colab.os, "kill", lambda *a: killed.append(a))
    colab.ensure_versions_or_restart(pins)
    assert not killed
    monkeypatch.setattr(numpy, "__version__", "0.0.0")   # as if Colab preloaded another numpy
    colab.ensure_versions_or_restart(pins)
    assert len(killed) == 1
    with pytest.raises(AssertionError, match="pip did not install"):
        colab.ensure_versions_or_restart({"numpy": "0.0.0"})
