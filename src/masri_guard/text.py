"""Text normalisation and script detection."""
import re
import unicodedata

_DIACRITICS = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u0640]")
_LETTER_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه"})
_ARABIC = re.compile(r"[\u0600-\u06ff]")
_LATIN = re.compile(r"[A-Za-z]")


def normalize(text: str) -> str:
    """Fold spelling variants so near-identical prompts compare equal."""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _DIACRITICS.sub("", text).translate(_LETTER_MAP)
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def script_of(text: str) -> str:
    """Return 'arabic', 'latin' (English or Franco), 'mixed' or 'other'."""
    arabic = len(_ARABIC.findall(text))
    latin = len(_LATIN.findall(text))
    if arabic + latin == 0:
        return "other"
    share = arabic / (arabic + latin)
    if share >= 0.9:
        return "arabic"
    return "latin" if share <= 0.1 else "mixed"
