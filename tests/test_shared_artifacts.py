"""Research artifacts must be readable across authorized NAS accounts when requested."""

import pytest

from sgc_rfdetr.io import read_json, write_json


@pytest.mark.parametrize("shared,mode", [("0", 0o600), ("1", 0o644)])
def test_json_visibility_is_opt_in(tmp_path, monkeypatch, shared, mode):
    monkeypatch.setenv("SGC_SHARED_ARTIFACTS", shared)
    path = tmp_path / "metrics.json"
    write_json(path, {"AP": 2.0})
    assert path.stat().st_mode & 0o777 == mode
    assert read_json(path) == {"AP": 2.0}
