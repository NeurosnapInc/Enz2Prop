"""Checkpoint integrity checks for the public inference path."""

import pytest

from enz2prop import checkpoints


def test_wrong_bundle_hash_rejected_before_loading(tmp_path):
    path = tmp_path / "not-a-checkpoint"
    path.write_text("not a checkpoint")
    with pytest.raises(ValueError, match="hash"):
        checkpoints.load_bundle(path, expected_sha256="wrong")
