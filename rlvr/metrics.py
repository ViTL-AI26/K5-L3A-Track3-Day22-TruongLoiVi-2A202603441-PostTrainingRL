"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _finite_number(value) -> bool:
    """Accept built-in finite numeric values while rejecting bool."""
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _mean(values: list[float]) -> float:
    """Return the arithmetic mean for a known non-empty collection."""
    return sum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if (type(n) is not int or type(c) is not int or type(k) is not int
            or n < 1 or not 0 <= c <= n or not 1 <= k <= n):
        raise ValueError("n, c và k không hợp lệ.")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if (not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict)
            or not a or set(a) != set(b) or set(a) != set(families)
            or type(iters) is not int or iters < 1 or type(seed) is not int):
        raise ValueError("Đầu vào bootstrap không hợp lệ.")
    for task_id in a:
        if (not isinstance(task_id, str) or not task_id or not _finite_number(a[task_id])
                or not _finite_number(b[task_id]) or not isinstance(families[task_id], str)
                or not families[task_id]):
            raise ValueError("ID, họ hoặc điểm bootstrap không hợp lệ.")
    grouped = {}
    deltas = {}
    for task_id in sorted(a):
        deltas[task_id] = a[task_id] - b[task_id]
        grouped.setdefault(families[task_id], []).append(task_id)
    rng = random.Random(seed)
    estimates = []
    for _ in range(iters):
        sampled = []
        for family in sorted(grouped):
            task_ids = grouped[family]
            sampled.extend(deltas[task_ids[rng.randrange(len(task_ids))]]
                           for _ in range(len(task_ids)))
        estimates.append(_mean(sampled))
    estimates.sort()
    low = estimates[math.ceil(0.025 * iters) - 1]
    high = estimates[math.ceil(0.975 * iters) - 1]
    return float(_mean(list(deltas.values()))), float(low), float(high)


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if isinstance(k_list, str):
        raise ValueError("k_list không hợp lệ.")
    try:
        ks = list(k_list)
    except TypeError as error:
        raise ValueError("k_list không hợp lệ.") from error
    if (not ks or len(set(ks)) != len(ks)
            or any(type(k) is not int or k < 1 for k in ks)):
        raise ValueError("k_list phải gồm các số nguyên dương khác nhau.")
    if not rows:
        return {}

    grouped = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi completion phải là dict.")
        checkpoint, family, task_id = (row.get(field) for field in ("checkpoint", "family", "id"))
        sample_idx = row.get("sample_idx")
        if (not isinstance(checkpoint, str) or not checkpoint or not isinstance(family, str) or not family
                or not isinstance(task_id, str) or not task_id or type(sample_idx) is not int or sample_idx < 0
                or type(row.get("greedy")) is not bool or type(row.get("formatted")) is not bool
                or type(row.get("truncated")) is not bool or type(row.get("correct")) is not int
                or row["correct"] not in {0, 1} or type(row.get("length")) is not int or row["length"] < 0):
            raise ValueError("Schema completion không hợp lệ.")
        grouped.setdefault((checkpoint, task_id), []).append(row)

    for (checkpoint, task_id), task_rows in grouped.items():
        families = {row["family"] for row in task_rows}
        sample_indexes = [row["sample_idx"] for row in task_rows]
        normal = [row for row in task_rows if not row["greedy"]]
        greedy = [row for row in task_rows if row["greedy"]]
        if (len(families) != 1 or len(sample_indexes) != len(set(sample_indexes))
                or not normal or len(greedy) != 1 or any(k > len(normal) for k in ks)):
            raise ValueError(f"Completion không hợp lệ: {checkpoint}/{task_id}")

    def score(subset):
        by_task = {}
        for (checkpoint, task_id), task_rows in grouped.items():
            selected = [row for row in task_rows if row in subset]
            if selected:
                by_task[task_id] = selected
        pass_scores = {
            f"pass_at_{k}": _mean([pass_at_k(len([row for row in task_rows if not row["greedy"]]),
                                               sum(row["correct"] for row in task_rows if not row["greedy"]), k)
                                    for task_rows in by_task.values()])
            for k in ks
        }
        greedy_scores = [row["correct"] for task_rows in by_task.values()
                         for row in task_rows if row["greedy"]]
        all_rows = [row for task_rows in by_task.values() for row in task_rows]
        return pass_scores | {
            "greedy_accuracy": _mean(greedy_scores),
            "format_rate": _mean([row["formatted"] for row in all_rows]),
            "truncation_rate": _mean([row["truncated"] for row in all_rows]),
            "mean_length": _mean([row["length"] for row in all_rows]),
        }

    summaries = {}
    checkpoints = sorted({checkpoint for checkpoint, _ in grouped})
    for checkpoint in checkpoints:
        checkpoint_keys = [key for key in grouped if key[0] == checkpoint]
        checkpoint_rows = [row for key in checkpoint_keys for row in grouped[key]]
        family_scores = {}
        for family in sorted({row["family"] for row in checkpoint_rows}):
            family_rows = [row for row in checkpoint_rows if row["family"] == family]
            family_scores[family] = score(family_rows)
        summaries[checkpoint] = score(checkpoint_rows) | {"by_family": family_scores}
    return summaries
