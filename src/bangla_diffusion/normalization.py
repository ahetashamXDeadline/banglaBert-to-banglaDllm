from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

_BENGALI = re.compile(r"[\u0980-\u09ff]")


def bengali_fraction(text: str) -> float:
    visible = [character for character in text if not character.isspace()]
    if not visible:
        return 0.0
    return sum(bool(_BENGALI.match(character)) for character in visible) / len(visible)


def get_normalizer(name: str) -> Callable[[str], str]:
    if name == "none":
        return lambda text: text
    if name == "unicode":
        return lambda text: unicodedata.normalize("NFKC", text)
    if name != "banglabert":
        raise ValueError(f"Unknown normalizer: {name}")
    try:
        from normalizer import normalize
    except ImportError as error:
        raise RuntimeError(
            "BanglaBERT normalization is enabled, but csebuetnlp/normalizer is "
            "not installed. Run scripts/setup_windows.ps1 (Windows) or "
            "scripts/setup_4090.sh (Linux), or set normalizer='unicode'."
        ) from error

    def normalize_bangla(text: str) -> str:
        return normalize(
            text,
            unicode_norm="NFKC",
            punct_replacement=None,
            url_replacement=None,
            emoji_replacement=None,
            apply_unicode_norm_last=True,
        )

    return normalize_bangla
