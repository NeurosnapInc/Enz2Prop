import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


def test_heldout_sequences_come_from_the_bound_raw_rows(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cache_recursive import heldout_rows

    seq = "ACD"
    ident = dict(
        row_index=1,
        pair_id="one",
        graph_key="graph",
        sequence_sha256=hashlib.sha256(seq.encode()).hexdigest(),
    )
    raw = dict(ident, sequence=seq, observed={"km": True}, targets={"km": 1.0})
    path = tmp_path / "heldout/rows.json"
    path.parent.mkdir()
    path.write_text(json.dumps([raw]))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setitem(
        sys.modules, "finish_binding_modes", SimpleNamespace(HELD_REFS={"rows.json": digest})
    )
    endpoint = dict(ident, observed=True, target=1.0)
    view = SimpleNamespace(endpoint="km", rows=lambda split: [endpoint])

    rows, ref = heldout_rows(tmp_path, [view])
    assert rows == [raw] and ref == {"path": str(path), "sha256": digest}
    for key, value in (("pair_id", "two"), ("observed", False), ("target", 2.0)):
        with monkeypatch.context() as change:
            change.setitem(endpoint, key, value)
            with pytest.raises(ValueError, match="endpoint manifest"):
                heldout_rows(tmp_path, [view])
    path.write_text("[]")
    with pytest.raises(ValueError, match="hash mismatch"):
        heldout_rows(tmp_path, [view])
