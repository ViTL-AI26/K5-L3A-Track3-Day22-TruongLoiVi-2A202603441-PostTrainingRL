"""Scalar exercises for grouped policy objectives."""

import math


def _finite_number(value) -> bool:
    """Accept finite built-in numeric scalars while rejecting bool."""
    return ((type(value) is int) or (type(value) is float and math.isfinite(value)))


def _sample_std(values: list[float]) -> float:
    """Compute sample standard deviation, using zero for a singleton."""
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if (not isinstance(rewards, list) or any(not _finite_number(value) for value in rewards)
            or type(G) is not int or G < 1 or len(rewards) % G
            or scale not in {"group", "batch", "none"}
            or not _finite_number(eps) or eps < 0):
        raise ValueError("Tham số advantage không hợp lệ.")
    if not rewards:
        return [], 0.0
    batch_std = _sample_std(rewards) if scale == "batch" else None
    advantages, zero_groups = [], 0
    for offset in range(0, len(rewards), G):
        group = rewards[offset:offset + G]
        mean = sum(group) / G
        group_std = _sample_std(group)
        used_std = batch_std if scale == "batch" else group_std
        if used_std <= 1e-8:
            zero_groups += 1
        denominator = 1.0 if scale == "none" else used_std + eps
        advantages.extend(0.0 if denominator == 0 else (value - mean) / denominator
                          for value in group)
    return advantages, zero_groups / (len(rewards) // G)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if eps_high is None:
        eps_high = eps_low
    if (not _finite_number(ratio) or ratio < 0 or not _finite_number(adv)
            or not _finite_number(eps_low) or eps_low < 0
            or not _finite_number(eps_high) or eps_high < 0):
        raise ValueError("Tham số clip không hợp lệ.")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return float(-min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if (not isinstance(per_token, list) or not isinstance(mask, list)
            or len(per_token) != len(mask) or loss_type not in {"grpo", "dapo"}):
        raise ValueError("Batch loss không hợp lệ.")
    kept_by_completion = []
    for values, flags in zip(per_token, mask, strict=True):
        if (not isinstance(values, list) or not isinstance(flags, list) or len(values) != len(flags)
                or any(not _finite_number(value) for value in values)
                or any(type(flag) is not int or flag not in {0, 1} for flag in flags)):
            raise ValueError("Token loss hoặc mask không hợp lệ.")
        kept_by_completion.append([value for value, flag in zip(values, flags, strict=True) if flag])
    if loss_type == "grpo":
        if not kept_by_completion:
            return 0.0
        return sum(sum(values) / len(values) if values else 0.0
                   for values in kept_by_completion) / len(kept_by_completion)
    kept = [value for values in kept_by_completion for value in values]
    return sum(kept) / len(kept) if kept else 0.0
