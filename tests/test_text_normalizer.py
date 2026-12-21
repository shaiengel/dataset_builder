from dataset_builder.infrastructure.text_normalizer import TextNormalizer
from dataset_builder.infrastructure.whisper_dataset_generator import normalize_asr_text


def test_default_keeps_whisper_special_chars():
    assert TextNormalizer().normalize(" a <b> c|d") == " a <b> c|d"


def test_excluded_chars_are_removed():
    assert TextNormalizer(excluded_chars="<>|").normalize(" a <b> c|d") == " a b cd"


def test_english_hebrew_digits_and_punctuation_preserved():
    text = " אמר רבא, see page 12: מאי טעמא? כן! \"quote\" (x) 5% ₪3"
    assert TextNormalizer(excluded_chars="<>|").normalize(text) == text


def test_niqqud_stripped_and_whitespace_collapsed():
    assert TextNormalizer().normalize(" שָׁלוֹם   עולם ") == " שלום עולם "


def test_whisper_wrapper_matches_default_normalizer():
    text = " hello — world… <x>"
    assert normalize_asr_text(text) == TextNormalizer().normalize(text)
