"""Download and validate the pinned Qwen snapshot before a GPU run.

The normal Hugging Face cache is deliberately not used for Day22 GPU evidence.
This module downloads the exact immutable revision into a caller-provided cache,
validates the tokenizer JSON and every safetensors shard named by the model
index, then lets Transformers load that same cache in offline mode.
"""

import argparse
import json
from pathlib import Path
import struct
from typing import Callable

from rlvr.prompting import MODEL, REVISION


MAX_HEADER_BYTES = 100 * 1024 * 1024
REQUIRED_JSON = ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json",
                 "model.safetensors.index.json")


class ModelSnapshotError(ValueError):
    """A local model snapshot is incomplete or cannot safely be loaded."""


def _read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelSnapshotError(f"{label} không phải JSON UTF-8 hợp lệ: {path}") from error
    if not isinstance(value, dict):
        raise ModelSnapshotError(f"{label} phải là JSON object: {path}")
    return value


def read_safetensors_header(path: Path) -> dict:
    """Read a safetensors header without materialising tensors in RAM or GPU memory."""
    try:
        size = path.stat().st_size
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ModelSnapshotError(f"safetensors rỗng hoặc bị cắt trước header: {path}")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 2 <= header_size <= MAX_HEADER_BYTES:
                raise ModelSnapshotError(
                    f"safetensors có header không hợp lệ ({header_size} bytes): {path}. "
                    "Đây thường là blob cache bị hỏng, HTML lỗi, hoặc Git-LFS pointer."
                )
            if header_size > size - 8:
                raise ModelSnapshotError(
                    f"safetensors bị cắt: header {header_size} bytes nhưng tệp chỉ có {size} bytes: {path}"
                )
            raw = stream.read(header_size)
    except OSError as error:
        raise ModelSnapshotError(f"Không đọc được safetensors: {path}") from error
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ModelSnapshotError(
            f"safetensors có header JSON không hợp lệ: {path}. "
            "Tệp không phải trọng số hoàn chỉnh của revision đã khóa."
        ) from error
    if not isinstance(header, dict) or not header:
        raise ModelSnapshotError(f"safetensors thiếu header tensor: {path}")
    payload_size = size - 8 - header_size
    tensor_count = 0
    for name, descriptor in header.items():
        if name == "__metadata__":
            continue
        tensor_count += 1
        if not isinstance(descriptor, dict) or not isinstance(descriptor.get("data_offsets"), list):
            raise ModelSnapshotError(f"safetensors có descriptor không hợp lệ cho {name!r}: {path}")
        offsets = descriptor["data_offsets"]
        if (len(offsets) != 2 or any(type(item) is not int for item in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= payload_size):
            raise ModelSnapshotError(f"safetensors bị cắt hoặc offset không hợp lệ cho {name!r}: {path}")
    if not tensor_count:
        raise ModelSnapshotError(f"safetensors không chứa tensor nào: {path}")
    return header


def validate_safetensors_file(path: Path, expected_tensors: set[str], *,
                              opener: Callable | None = None) -> None:
    """Validate header, tensor offsets, and exact tensor names against the index."""
    header = read_safetensors_header(path)
    actual_header_tensors = {name for name in header if name != "__metadata__"}
    if actual_header_tensors != expected_tensors:
        missing, extra = expected_tensors - actual_header_tensors, actual_header_tensors - expected_tensors
        raise ModelSnapshotError(
            f"Shard không khớp model index: {path}; thiếu={len(missing)}, dư={len(extra)}."
        )
    if opener is None:
        try:
            from safetensors import safe_open
        except ImportError as error:
            raise ModelSnapshotError("Thiếu safetensors; cài requirements-gpu.txt trước khi chuẩn bị model.") from error
        opener = safe_open
    try:
        with opener(str(path), framework="pt", device="cpu") as reader:
            actual_reader_tensors = set(reader.keys())
    except Exception as error:  # Rust binding reports SafetensorError subclasses.
        raise ModelSnapshotError(f"safetensors không thể được mở an toàn: {path}: {error}") from error
    if actual_reader_tensors != expected_tensors:
        raise ModelSnapshotError(f"safetensors reader không khớp model index: {path}")


def validate_model_snapshot(snapshot_dir: str | Path, *, model: str = MODEL,
                            revision: str = REVISION, opener: Callable | None = None) -> dict:
    """Validate the exact snapshot directory produced by ``snapshot_download``."""
    if model != MODEL or revision != REVISION:
        raise ModelSnapshotError(
            f"Chỉ chấp nhận snapshot {MODEL}@{REVISION}; nhận {model}@{revision}."
        )
    directory = Path(snapshot_dir)
    if not directory.is_dir():
        raise ModelSnapshotError(f"Thiếu snapshot local: {directory}")
    if directory.name != revision:
        raise ModelSnapshotError(
            f"Snapshot không phải revision đã khóa {revision}: {directory}. "
            "Chuẩn bị lại bằng gpu.model_snapshot."
        )
    for name in REQUIRED_JSON:
        _read_json(directory / name, name)
    index = _read_json(directory / "model.safetensors.index.json", "model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map or not all(
        isinstance(name, str) and isinstance(shard, str) for name, shard in weight_map.items()
    ):
        raise ModelSnapshotError("model.safetensors.index.json thiếu weight_map hợp lệ.")
    shards = sorted(set(weight_map.values()))
    if any(Path(shard).name != shard or not shard.endswith(".safetensors") for shard in shards):
        raise ModelSnapshotError("model index chứa đường dẫn shard không an toàn hoặc không phải safetensors.")
    expected = {shard: {name for name, value in weight_map.items() if value == shard} for shard in shards}
    for shard in shards:
        validate_safetensors_file(directory / shard, expected[shard], opener=opener)
    return {"model": model, "revision": revision, "snapshot": str(directory),
            "shards": shards, "tensor_count": len(weight_map)}


def prepare_model_snapshot(cache_dir: str | Path, *, refresh: bool = False,
                           model: str = MODEL, revision: str = REVISION) -> dict:
    """Resolve the immutable revision in a dedicated Hub cache, then validate it."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise ModelSnapshotError("Thiếu huggingface_hub; cài requirements-gpu.txt trước khi chuẩn bị model.") from error
    cache = Path(cache_dir)
    try:
        snapshot = snapshot_download(repo_id=model, revision=revision, cache_dir=str(cache),
                                     force_download=refresh, local_files_only=not refresh)
    except Exception as error:
        action = "Kiểm tra Internet rồi chạy lại với --refresh" if refresh else "Chạy lại với --refresh"
        raise ModelSnapshotError(f"Không thể lấy snapshot {model}@{revision}: {error}. {action}.") from error
    return validate_model_snapshot(snapshot, model=model, revision=revision)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, help="Thư mục cache Hub riêng cho model Day22.")
    parser.add_argument("--refresh", action="store_true", help="Tải lại revision đã khóa trước khi kiểm.")
    args = parser.parse_args(argv)
    try:
        result = prepare_model_snapshot(args.cache_dir, refresh=args.refresh)
    except ModelSnapshotError as error:
        print(f"Snapshot model không hợp lệ: {error}")
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
