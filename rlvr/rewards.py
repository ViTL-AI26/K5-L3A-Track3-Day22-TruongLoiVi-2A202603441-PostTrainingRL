"""Conversational reward callbacks for TRL."""

from .verifiers import is_truncated, parse_final_line, verify_final_line


def _completion_texts(completions) -> list[str]:
    """Validate the one-message conversational completion shape."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    texts = []
    for completion in completions:
        if (not isinstance(completion, list) or len(completion) != 1
                or not isinstance(completion[0], dict)
                or not isinstance(completion[0].get("content"), str)):
            raise ValueError("Completion hội thoại không hợp lệ.")
        texts.append(completion[0]["content"])
    return texts


def _token_batch(completion_ids, max_len: int) -> list[list[int]]:
    """Validate IDs with the same token domain as is_truncated."""
    if type(max_len) is not int or max_len < 1 or not isinstance(completion_ids, list):
        raise ValueError("completion_ids hoặc max_len không hợp lệ.")
    for ids in completion_ids:
        if not isinstance(ids, list) or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("Token ID không hợp lệ.")
    return completion_ids


def _eos_values(kwargs) -> set[int]:
    """Collect and validate the optional singleton and list EOS inputs."""
    eos = set()
    singleton = kwargs.get("eos_token_id")
    if singleton is not None:
        if type(singleton) is not int or singleton < 0:
            raise ValueError("eos_token_id không hợp lệ.")
        eos.add(singleton)
    many = kwargs.get("eos_token_ids")
    if many is not None:
        if not isinstance(many, list) or any(type(token) is not int or token < 0 for token in many):
            raise ValueError("eos_token_ids không hợp lệ.")
        eos.update(many)
    return eos


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _completion_texts(completions)
    max_len = kwargs.get("max_len", 128)
    ids_batch = _token_batch(completion_ids, max_len)
    if not isinstance(answer, list) or any(not isinstance(value, str) for value in answer):
        raise ValueError("answer phải là list chuỗi.")
    if len(texts) != len(answer) or len(texts) != len(ids_batch):
        raise ValueError("Các batch reward phải cùng độ dài.")
    eos = _eos_values(kwargs)
    return [verify_final_line(text, target, len(ids) >= max_len and not eos.intersection(ids))
            for text, target, ids in zip(texts, answer, ids_batch, strict=True)]


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    return [0.1 if parse_final_line(text) is not None else 0.0
            for text in _completion_texts(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    ids_batch = _token_batch(completion_ids, max_len)
    if type(cache) is not int or not 1 <= cache <= max_len:
        raise ValueError("cache không hợp lệ.")
    start = max_len - cache
    penalties = []
    for ids in ids_batch:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(-float(length - start) / cache)
    return penalties
