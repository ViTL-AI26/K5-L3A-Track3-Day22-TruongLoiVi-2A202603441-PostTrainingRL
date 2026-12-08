"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash


def _invalid(message: str) -> ValueError:
    """Create a consistent validation error for public and hidden inputs."""
    return ValueError(message)


def _require_int(value, name: str, *, minimum=None, maximum=None) -> None:
    """Validate an integer parameter while rejecting bool, an int subclass."""
    if type(value) is not int or (minimum is not None and value < minimum) or (
            maximum is not None and value > maximum):
        raise _invalid(f"{name} không hợp lệ.")


def _validated_passrates(passrates: list[dict]) -> dict[str, dict]:
    """Validate the shared pass-rate schema and index its unique IDs."""
    if not isinstance(passrates, list):
        raise _invalid("Passrate phải là danh sách.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise _invalid("Mỗi passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise _invalid("Passrate thiếu id hoặc family hợp lệ.")
        if type(c) is not int or not 0 <= c <= 8:
            raise _invalid("c phải là số nguyên từ 0 đến 8.")
        if "n" in row and (type(row["n"]) is not int or row["n"] != 8):
            raise _invalid("n của passrate phải bằng 8.")
        if task_id in by_id:
            raise _invalid("ID passrate bị trùng.")
        by_id[task_id] = row
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là chuỗi.")

    class Parser:
        """Recursive-descent parser for the deliberately small expression grammar."""

        def __init__(self, source: str):
            self.source = source
            self.index = 0

        def spaces(self):
            while self.index < len(self.source) and self.source[self.index].isspace():
                self.index += 1

        def primary(self):
            self.spaces()
            if self.index >= len(self.source):
                raise _invalid("Biểu thức thiếu toán hạng.")
            if self.source[self.index] == "(":
                self.index += 1
                value = self.expression()
                self.spaces()
                if self.index >= len(self.source) or self.source[self.index] != ")":
                    raise _invalid("Thiếu ngoặc đóng.")
                self.index += 1
                return value
            negative = self.source[self.index] == "-"
            if negative:
                self.index += 1
                # A unary minus is permitted only immediately before an ASCII literal.
                if (self.index >= len(self.source)
                        or not ("0" <= self.source[self.index] <= "9")):
                    raise _invalid("Dấu âm một ngôi phải đứng liền trước số nguyên.")
            if self.index >= len(self.source) or not ("0" <= self.source[self.index] <= "9"):
                raise _invalid("Ký tự trong biểu thức không hợp lệ.")
            start = self.index
            while self.index < len(self.source) and "0" <= self.source[self.index] <= "9":
                self.index += 1
            value = str(int(self.source[start:self.index]))
            return "-" + value if negative and value != "0" else value

        def product(self):
            value = self.primary()
            while True:
                self.spaces()
                if self.index >= len(self.source) or self.source[self.index] != "*":
                    return value
                self.index += 1
                other = self.primary()
                left, right = sorted((value, other))
                value = f"({left}*{right})"

        def expression(self):
            value = self.product()
            while True:
                self.spaces()
                if self.index >= len(self.source) or self.source[self.index] not in "+-":
                    return value
                operator = self.source[self.index]
                self.index += 1
                other = self.product()
                if operator == "+":
                    left, right = sorted((value, other))
                    value = f"({left}+{right})"
                else:
                    value = f"({value}-{other})"

    parser = Parser(expr)
    result = parser.expression()
    parser.spaces()
    if parser.index != len(expr):
        raise _invalid("Cú pháp biểu thức không hợp lệ.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise _invalid("rows hoặc heldout_families không hợp lệ.")
    if any(not isinstance(family, str) or not family for family in heldout_families):
        raise _invalid("Họ held-out không hợp lệ.")
    heldout = set(heldout_families)
    valid_splits = {"train_pool", "dev", "heldout"}
    priority = {"heldout": 0, "dev": 1, "train_pool": 2}
    checked = []
    for row in rows:
        if not isinstance(row, dict):
            raise _invalid("Mỗi task phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        source_split = row.get("split")
        if (not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family
                or not isinstance(expr, str) or not isinstance(prompt, list)
                or any(not isinstance(message, dict) for message in prompt)
                or source_split not in valid_splits):
            raise _invalid("Schema task không hợp lệ.")
        if family not in heldout and source_split not in {"train_pool", "dev"}:
            raise _invalid("Họ train/dev không được gán heldout.")
        try:
            prompt_digest = prompt_hash(prompt)
            serialized = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise _invalid("Task không thể chuẩn hóa JSON.") from error
        checked.append((task_id, priority[source_split], serialized, row, prompt_digest,
                        expr_fingerprint(expr)))

    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_expressions = set(), set(), set()
    for task_id, _, _, row, prompt_digest, fingerprint in sorted(checked, key=lambda item: item[:3]):
        if task_id in seen_ids or prompt_digest in seen_prompts or fingerprint in seen_expressions:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(prompt_digest)
        seen_expressions.add(fingerprint)
        destination = "heldout" if row["family"] in heldout else row["split"]
        result[destination].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if type(p) not in {int, float}:
        raise _invalid("p phải là số hữu hạn trong [0, 1].")
    if (type(p) is float and not math.isfinite(p)) or not 0 <= p <= 1:
        raise _invalid("p phải là số hữu hạn trong [0, 1].")
    _require_int(G, "G", minimum=1)
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    _require_int(n, "n", minimum=0)
    _require_int(lo, "lo", minimum=0, maximum=8)
    _require_int(hi, "hi", minimum=0, maximum=8)
    if lo > hi or type(per_family) is not bool:
        raise _invalid("Giới hạn hoặc per_family không hợp lệ.")
    by_id = _validated_passrates(passrates)
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise _invalid("Không đủ ID đủ điều kiện.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    grouped = {}
    for row in eligible:
        grouped.setdefault(row["family"], []).append(row["id"])
    selected, positions = [], {family: 0 for family in grouped}
    while len(selected) < n:
        for family in sorted(grouped):
            position = positions[family]
            if position < len(grouped[family]):
                selected.append(grouped[family][position])
                positions[family] += 1
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validated_passrates(passrates)
    if not isinstance(ids, list) or any(not isinstance(task_id, str) or not task_id for task_id in ids):
        raise _invalid("ids không hợp lệ.")
    if len(set(ids)) != len(ids):
        raise _invalid("ID được yêu cầu bị trùng.")
    if any(task_id not in by_id for task_id in ids):
        raise _invalid("ID được yêu cầu không có passrate.")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id]["c"] / 8, G) for task_id in ids) / len(ids)
