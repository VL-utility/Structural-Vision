"""Small deterministic feature functions shared by modality adapters."""

from __future__ import annotations

from collections import Counter
import math
import re
import statistics
from typing import Iterable


def shannon_entropy(values: Iterable[object]) -> float:
    counts = Counter(values)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum(
        (count / total) * math.log2(count / total)
        for count in counts.values()
        if count
    )


def text_features(text: str) -> dict[str, float]:
    """Return bounded content-derived measurements while keeping raw text separate."""
    length = len(text)
    words = re.findall(r"\w+", text, flags=re.UNICODE)
    return {
        "text.char_count": float(length),
        "text.word_count": float(len(words)),
        "text.unique_char_ratio": len(set(text)) / length if length else 0.0,
        "text.digit_ratio": sum(char.isdigit() for char in text) / length if length else 0.0,
        "text.alpha_ratio": sum(char.isalpha() for char in text) / length if length else 0.0,
        "text.upper_ratio": sum(char.isupper() for char in text) / length if length else 0.0,
        "text.whitespace_ratio": sum(char.isspace() for char in text) / length if length else 0.0,
        "text.punctuation_ratio": sum(not char.isalnum() and not char.isspace() for char in text) / length if length else 0.0,
        "text.entropy": shannon_entropy(text),
    }


def numeric_features(value: str) -> dict[str, float]:
    """Describe a scalar string, adding scale-compressed numeric evidence when valid."""
    result = text_features(value)
    try:
        number = float(value.strip())
    except (TypeError, ValueError):
        result["value.is_numeric"] = 0.0
        return result
    if not math.isfinite(number):
        result["value.is_numeric"] = 0.0
        return result
    result["value.is_numeric"] = 1.0
    result["value.numeric_log_abs"] = math.copysign(math.log1p(abs(number)), number)
    result["value.numeric_sign"] = float((number > 0) - (number < 0))
    return result


def mean_or_zero(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def std_or_zero(values: list[float]) -> float:
    return statistics.pstdev(values) if len(values) > 1 else 0.0
