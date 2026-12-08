"""Quantify weak-verifier false positives and held-out inflation."""

from .verifiers import verify_final_line, weak_verifier


def _validate_negative_row(row: dict) -> None:
    """Validate the shared verifier inputs used for a negative example."""
    if (not isinstance(row, dict) or type(row.get("label")) is not bool
            or type(row.get("truncated")) is not bool
            or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)):
        raise ValueError("Negative case không hợp lệ.")


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    for row in rows:
        _validate_negative_row(row)
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    denominator = len(negatives)
    return {
        "weak": sum(weak_verifier(row["text"], row["answer"]) == 1.0 for row in negatives) / denominator,
        "strict": sum(verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
                      for row in negatives) / denominator,
    }


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    candidates = []
    for row in rows:
        if (not isinstance(row, dict) or not isinstance(row.get("checkpoint"), str)
                or not row["checkpoint"] or not isinstance(row.get("family"), str) or not row["family"]
                or not isinstance(row.get("id"), str) or not row["id"]
                or not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str)
                or type(row.get("sample_idx")) is not int or row["sample_idx"] < 0
                or type(row.get("greedy")) is not bool or type(row.get("truncated")) is not bool):
            raise ValueError("Raw evaluation row không hợp lệ.")
        if row["checkpoint"] == "dapo" and not row["greedy"]:
            candidates.append(row)
    by_id = {}
    families = {}
    seen = set()
    for row in candidates:
        key = (row["id"], row["sample_idx"])
        if key in seen:
            raise ValueError("Mẫu DAPO bị trùng.")
        seen.add(key)
        if row["id"] in families and families[row["id"]] != row["family"]:
            raise ValueError("ID thuộc nhiều họ.")
        families[row["id"]] = row["family"]
        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"]
        )
        by_id.setdefault(row["id"], []).append(delta)
    by_family = {}
    for task_id, values in by_id.items():
        by_family.setdefault(families[task_id], []).append(sum(values) / len(values))
    return {family: sum(by_family[family]) / len(by_family[family]) for family in sorted(by_family)}
