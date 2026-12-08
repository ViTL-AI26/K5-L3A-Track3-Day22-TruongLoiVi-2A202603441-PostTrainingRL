"""Offline regression tests for the verified Day22 model snapshot gate."""

import json
from pathlib import Path
import struct

import pytest

from gpu.model_snapshot import ModelSnapshotError, validate_model_snapshot, validate_safetensors_file
from rlvr.prompting import REVISION


class _Reader:
    def __init__(self, names):
        self.names = names

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        return False

    def keys(self):
        return self.names


def _opener(names):
    return lambda *args, **kwargs: _Reader(names)


def _write_safetensors(path: Path, names=("weight",), *, payload=b"x"):
    header = {name: {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]}
              for name in names}
    raw = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + payload)


def _snapshot(tmp_path: Path) -> Path:
    root = tmp_path / REVISION
    root.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        (root / name).write_text("{}", encoding="utf-8")
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {"weight": "model.safetensors"}}),
        encoding="utf-8",
    )
    _write_safetensors(root / "model.safetensors")
    return root


@pytest.mark.parametrize("payload", [b"", b"\x01\x00\x00", b"<html>error</html>"])
def test_corrupt_safetensors_header_is_rejected(tmp_path, payload):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(payload)
    with pytest.raises(ModelSnapshotError, match="safetensors"):
        validate_safetensors_file(path, {"weight"}, opener=_opener({"weight"}))


def test_truncated_safetensors_payload_is_rejected(tmp_path):
    path = tmp_path / "truncated.safetensors"
    header = json.dumps({"weight": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}}).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"x")
    with pytest.raises(ModelSnapshotError, match="cắt|offset"):
        validate_safetensors_file(path, {"weight"}, opener=_opener({"weight"}))


def test_incomplete_snapshot_missing_indexed_shard_is_rejected(tmp_path):
    snapshot = _snapshot(tmp_path)
    (snapshot / "model.safetensors").unlink()
    with pytest.raises(ModelSnapshotError, match="Không đọc được|safetensors"):
        validate_model_snapshot(snapshot, opener=_opener({"weight"}))


def test_index_tensor_mismatch_is_rejected(tmp_path):
    snapshot = _snapshot(tmp_path)
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {"other": "model.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ModelSnapshotError, match="khớp model index"):
        validate_model_snapshot(snapshot, opener=_opener({"weight"}))


def test_unsafe_indexed_shard_path_is_rejected(tmp_path):
    snapshot = _snapshot(tmp_path)
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {"weight": "../outside.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(ModelSnapshotError, match="không an toàn"):
        validate_model_snapshot(snapshot, opener=_opener({"weight"}))


def test_wrong_model_or_revision_is_rejected(tmp_path):
    snapshot = _snapshot(tmp_path)
    with pytest.raises(ModelSnapshotError, match="Chỉ chấp nhận"):
        validate_model_snapshot(snapshot, model="other/model", opener=_opener({"weight"}))


def test_valid_minimal_snapshot_uses_the_indexed_shard_only(tmp_path):
    snapshot = _snapshot(tmp_path)
    result = validate_model_snapshot(snapshot, opener=_opener({"weight"}))
    assert result["revision"] == REVISION
    assert result["shards"] == ["model.safetensors"]
