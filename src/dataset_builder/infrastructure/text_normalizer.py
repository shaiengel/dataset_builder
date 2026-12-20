import re
import unicodedata

from hebrew import Hebrew

# Typographic characters and spaces normalized before filtering
_REPLACEMENTS = {
    '\xa0': ' ',     # No-break space
    '\u200b': '',    # Zero-width space
    '\u200d': '',    # Zero-width joiner
    '\u200e': '',    # LTR mark
    '\u200f': '',    # RTL mark
    '‘': "'", '’': "'", '´': "'", # Smart single quotes / isolated accents
    '“': '"', '”': '"', '„': '"', # Smart double quotes
    '–': '-', '—': '-', '־': '-', # Dashes and Hebrew Maqaf
    '…': '...',      # Ellipsis
}

# Basic punctuation, Whisper special-token chars (<>|) and approved symbols
_ALLOWED_SYMBOLS = "!\"'(),-.:;?<>|/$%₪&"


class TextNormalizer:
    """Normalizes transcript text for ASR training; excluded_chars are removed from the allowed symbols."""

    def __init__(self, excluded_chars: str = "") -> None:
        allowed = "".join(c for c in _ALLOWED_SYMBOLS if c not in excluded_chars)
        # Keeps ONLY: English, digits, Hebrew base letters, Geresh/Gershayim, whitespace and allowed symbols
        self._not_allowed = re.compile(
            r"[^a-zA-Z0-9\u05D0-\u05EA\u05F3\u05F4\s" + re.escape(allowed) + r"]"
        )

    def normalize(self, text: str) -> str:
        if not text:
            return ""

        # 1. Normalize typographic characters & spaces
        for old, new in _REPLACEMENTS.items():
            text = text.replace(old, new)

        # 2. Latin accent normalization: decompose (NFD) and drop combining marks (Mn)
        text = ''.join(c for c in unicodedata.normalize('NFD', text)
                       if unicodedata.category(c) != 'Mn')

        # 3. Hebrew normalization: presentation forms, niqqud and cantillation marks
        text = Hebrew(text).normalize().no_niqqud().no_taamim().string

        # 4. Strict whitelist filter
        text = self._not_allowed.sub('', text)

        # 5. Collapse whitespace. Leading/trailing spaces are kept on purpose: Whisper segment text
        # carries meaningful boundary spaces next to its timestamp tokens.
        return re.sub(r'\s+', ' ', text)
