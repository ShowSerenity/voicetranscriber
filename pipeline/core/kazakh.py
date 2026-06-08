"""
kazakh.py — утилиты для казахского языка: word alignment между large-v3 и Tulpar.
Минимальный набор без Colab-зависимостей.
"""
from __future__ import annotations

import re
from typing import Any

# Казахские символы
_KZ_CHARS = set("ӘәҒғҚқҢңӨөҰұҮүҺһІі")


def _kz_word_count(text: str) -> int:
    return sum(1 for w in text.split() if any(c in _KZ_CHARS for c in w))


def _normalize_word(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def _is_kazakh_word(word: str) -> bool:
    return any(c in _KZ_CHARS for c in word)


def merge_large_tulpar_by_word_alignment(
    large_text: str,
    tulpar_text: str,
) -> tuple[str, list[str]]:
    """
    Заменить казахские слова в large-v3 транскрипте на версию Tulpar
    если Tulpar распознал казахские слова а large-v3 нет.
    Возвращает (merged_text, list_of_replacements).
    """
    if not large_text or not tulpar_text:
        return large_text or "", []

    large_words  = large_text.split()
    tulpar_words = tulpar_text.split()

    # Если Tulpar не нашёл казахских слов — не меняем ничего
    if _kz_word_count(tulpar_text) == 0:
        return large_text, []

    replacements: list[str] = []

    # Простая эвристика: заменяем слова, которые у large похожи на русские/другие,
    # но у tulpar есть казахский эквивалент на том же позиции
    merged = list(large_words)
    min_len = min(len(large_words), len(tulpar_words))
    for i in range(min_len):
        lw = large_words[i]
        tw = tulpar_words[i]
        if not _is_kazakh_word(tw):
            continue
        if _is_kazakh_word(lw):
            continue  # large уже распознал казахское — не трогаем
        norm_l = _normalize_word(lw)
        norm_t = _normalize_word(tw)
        if norm_l != norm_t:
            merged[i] = tw
            replacements.append(f"{lw}→{tw}")

    return " ".join(merged), replacements
