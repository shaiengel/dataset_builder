# Parakeet Training Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a pipeline (`parakeet_main.py`) that builds a HuggingFace dataset of ≤30s audio slices with plain-text
transcripts for fine-tuning NVIDIA Parakeet, reusing the existing S3 → parse → align → truncate flow.

**Architecture:** The `DatasetGenerator` ABC becomes model-agnostic (model parameters move to constructors, supplied by
DI) so `LessonProcessor` can drive either generator. A pure `WordSlicer` decides the cut points (latest ≥2s gap, else
≥1s, else longest; cut in the middle; long silences capped at 10s per side, the rest becomes text-free `is_silence`
slices). `ParakeetDatasetGenerator` turns slices into dataset rows. A `ParakeetContainer` (subclass of
`DependenciesContainer`) wires it all.

**Tech Stack:** Python 3.12, `uv`, `pytest`, `datasets`, `dependency-injector`, `pydub` (+ ffmpeg), stdlib `wave`,
`stable_whisper` (`Segment`, `WordTiming`).

**Spec:** `docs/superpowers/specs/2026-12-20-parakeet-dataset-design.md`

## Global Constraints

- Sample rate 16 kHz mono; audio stored in the dataset as MP3 bytes in an `Audio(sampling_rate=16000)` column.
- Slicer defaults: `max_duration=30.0`, `primary_gap=2.0`, `fallback_gap=1.0`, `max_edge_silence=10.0`, `min_silence_sample=2.0`.
- Parakeet text: `TextNormalizer(excluded_chars="<>|")`, punctuation and English kept, result `.strip()`-ed; `""` for silence slices.
- Whisper output must not change (existing tests `tests/test_merge_slice_segments.py`, `tests/test_transcript_spacing.py` keep passing unmodified).
- Parakeet output path `output/parakeet_dataset`; progress files `progress_parakeet.json` / `failed_parakeet.json`; log `parakeet_dataset_builder.log`.
- New config fields are env-overridable, following the existing `field(default_factory=lambda: os.getenv(...))` pattern.
- Run tests with `uv run pytest ...` from the repo root `C:\portal\dataset_builder` (Git Bash).
- Every commit message ends with the line `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A word that cannot fit in the window because of up to 10s of leading silence (e.g. a 25s word after a capped gap) — expected: cursor jumps to the word start, no infinite loop. Test: `test_word_that_does_not_fit_after_leading_silence_starts_its_own_slice` (Task 2).
2. The gap after the last window word is the best cut and its middle is past `cursor + 30` — expected: the slice ends exactly at 30s, never longer. Test: `test_gap_after_window_is_a_candidate_and_cut_is_clamped` (Task 2).
3. Overlapping / out-of-order word timings from the aligner — expected: no negative gaps, no slice shorter than its words, every word in exactly one slice. Test: `test_overlapping_words_do_not_break_invariants` (Task 2).
4. Lesson-wide invariants on irregular real-world-like timings — expected: ordered, non-overlapping, ≤30s, all words kept. Test: `test_invariants_on_random_lessons` (Task 2).
5. A WAV that is not 16 kHz mono 16-bit — expected: lesson logged and returns `None` rather than producing wrongly-timed audio. Test: `test_rejects_non_16k_wav` (Task 4).

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `src/dataset_builder/infrastructure/text_normalizer.py` | Create | `TextNormalizer` — ASR text cleanup with configurable excluded chars |
| `src/dataset_builder/domain/slice.py` | Create | `Slice` dataclass |
| `src/dataset_builder/infrastructure/word_slicer.py` | Create | `WordSlicer` — pure cut-point algorithm |
| `src/dataset_builder/infrastructure/parakeet_dataset_generator.py` | Create | `ParakeetDatasetGenerator` — slices → dataset rows |
| `src/dataset_builder/domain/dataset_generator.py` | Modify | Model-agnostic ABC signature |
| `src/dataset_builder/infrastructure/whisper_dataset_generator.py` | Modify | Use `TextNormalizer`; params in constructor |
| `src/dataset_builder/services/processor.py` | Modify | Inject `output_path`; new generator call |
| `src/dataset_builder/infrastructure/dependency_injection.py` | Modify | Pass `output_path`; add `ParakeetContainer` |
| `src/dataset_builder/config.py` | Modify | Parakeet fields |
| `parakeet_main.py` | Create | Entry point |
| `CLAUDE.md` | Modify | Document the pipeline |
| `tests/test_text_normalizer.py`, `tests/test_word_slicer.py`, `tests/test_parakeet_dataset_generator.py`, `tests/test_dependency_injection.py` | Create | Tests |

---

### Task 1: TextNormalizer

**Files:**
- Create: `src/dataset_builder/infrastructure/text_normalizer.py`
- Modify: `src/dataset_builder/infrastructure/whisper_dataset_generator.py:1-81` (replace the `normalize_asr_text` body)
- Test: `tests/test_text_normalizer.py`

**Interfaces:**
- Produces: `TextNormalizer(excluded_chars: str = "")`, method `normalize(text: str) -> str`. Collapses whitespace but does **not** strip leading/trailing spaces. `normalize_asr_text(text)` in `whisper_dataset_generator` remains and returns `TextNormalizer().normalize(text)`.

- [ ] **Step 1: Write the failing tests**

`tests/test_text_normalizer.py`:

```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_text_normalizer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'dataset_builder.infrastructure.text_normalizer'`

- [ ] **Step 3: Implement `TextNormalizer`**

`src/dataset_builder/infrastructure/text_normalizer.py`:

```python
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
```

- [ ] **Step 4: Replace `normalize_asr_text` in `whisper_dataset_generator.py` with a wrapper**

Delete the whole body of `def normalize_asr_text(...)` (currently lines 30–81) and the now-unused imports `re`, `unicodedata`, `from hebrew import Hebrew` **only if** nothing else in the file uses them (`re` and `unicodedata` are not used elsewhere; check with `grep -n "re\.\|unicodedata\|Hebrew" src/dataset_builder/infrastructure/whisper_dataset_generator.py` after the edit). Add:

```python
from dataset_builder.infrastructure.text_normalizer import TextNormalizer
```

and in place of the old function:

```python
_DEFAULT_NORMALIZER = TextNormalizer()


def normalize_asr_text(text: str) -> str:
    return _DEFAULT_NORMALIZER.normalize(text)
```

- [ ] **Step 5: Run all tests**

Run: `uv run pytest tests -v`
Expected: all PASS (including the existing `test_normalize_asr_text_*` tests in `tests/test_transcript_spacing.py`).

- [ ] **Step 6: Commit**

```bash
git add src/dataset_builder/infrastructure/text_normalizer.py src/dataset_builder/infrastructure/whisper_dataset_generator.py tests/test_text_normalizer.py
git commit -m "feat: extract TextNormalizer with configurable excluded chars

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Slice model and WordSlicer

**Files:**
- Create: `src/dataset_builder/domain/slice.py`
- Create: `src/dataset_builder/infrastructure/word_slicer.py`
- Test: `tests/test_word_slicer.py`

**Interfaces:**
- Consumes: `dataset_builder.domain.models.Word(word: str, start: float, end: float, probability: float)`.
- Produces:
  - `Slice(start: float, end: float, words: list[Word] = [], is_silence: bool = False)` with property `duration -> float`.
  - `WordSlicer(max_duration=30.0, primary_gap=2.0, fallback_gap=1.0, max_edge_silence=10.0, min_silence_sample=2.0)` with `slice(words: list[Word], audio_duration: float) -> list[Slice]`. Attributes `_max_duration`, `_primary_gap`, `_fallback_gap`, `_max_edge_silence`, `_min_silence_sample` (Task 5's DI test reads `_max_edge_silence`).

- [ ] **Step 1: Write the failing tests**

`tests/test_word_slicer.py`:

```python
import random

import pytest

from dataset_builder.domain.models import Word
from dataset_builder.infrastructure.word_slicer import WordSlicer


def _w(start: float, end: float, text: str = " x") -> Word:
    return Word(word=text, start=start, end=end, probability=1.0)


def _spans(slices) -> list[tuple[float, float, bool]]:
    return [(round(s.start, 3), round(s.end, 3), s.is_silence) for s in slices]


def test_no_words_gives_no_slices():
    assert WordSlicer().slice([], 10.0) == []


def test_all_words_fit_in_one_slice():
    words = [_w(1, 2), _w(3, 4)]
    slices = WordSlicer().slice(words, 10.0)
    assert _spans(slices) == [(0, 10, False)]
    assert slices[0].words == words


def test_latest_primary_gap_is_chosen():
    words = [_w(0, 5), _w(7, 8), _w(8.2, 12), _w(14.5, 20), _w(20.1, 29), _w(29.2, 35)]
    slices = WordSlicer().slice(words, 40.0)
    # gaps >= 2s at 5-7 and 12-14.5: the latest wins, cut at its middle
    assert _spans(slices) == [(0, 13.25, False), (13.25, 40, False)]
    assert slices[0].words == words[:3]
    assert slices[1].words == words[3:]


def test_fallback_gap_used_when_no_primary_gap():
    words = [_w(0, 10), _w(11.2, 20), _w(20.5, 29), _w(29.5, 40)]
    slices = WordSlicer().slice(words, 40.0)
    assert _spans(slices) == [(0, 10.6, False), (10.6, 40, False)]


def test_longest_gap_used_when_no_fallback_gap():
    words = [_w(0, 10), _w(10.3, 20), _w(20.8, 29), _w(29.1, 40)]
    slices = WordSlicer().slice(words, 40.0)
    assert _spans(slices) == [(0, 20.4, False), (20.4, 40, False)]


def test_gap_after_window_is_a_candidate_and_cut_is_clamped():
    words = [_w(0, 10), _w(10.1, 28), _w(33, 40)]
    slices = WordSlicer().slice(words, 45.0)
    # the 28-33 gap is the latest >= 2s; its middle (30.5) is past the 30s window, so the cut is at 30
    assert _spans(slices) == [(0, 30, False), (30, 45, False)]


def test_gap_up_to_twice_edge_is_cut_in_the_middle():
    words = [_w(0, 5), _w(25, 31)]
    slices = WordSlicer().slice(words, 35.0)
    assert _spans(slices) == [(0, 15, False), (15, 35, False)]


def test_long_gap_keeps_edges_and_emits_silence_slice():
    words = [_w(0, 5), _w(40, 45)]
    slices = WordSlicer().slice(words, 50.0)
    assert _spans(slices) == [(0, 15, False), (15, 30, True), (30, 50, False)]
    assert slices[1].words == []


def test_short_leftover_silence_is_dropped():
    words = [_w(0, 5), _w(26, 31)]
    slices = WordSlicer().slice(words, 35.0)
    # gap 21s: edges 5-15 and 16-26, the 1s middle is shorter than min_silence_sample
    assert _spans(slices) == [(0, 15, False), (16, 35, False)]


@pytest.mark.parametrize(
    "first_start, expected",
    [
        (7, [(0, 19, False)]),
        (11, [(1, 23, False)]),
        (15, [(0, 5, True), (5, 27, False)]),
        (50, [(0, 20, True), (20, 40, True), (40, 62, False)]),
    ],
)
def test_lesson_start(first_start, expected):
    slices = WordSlicer().slice([_w(first_start, first_start + 2)], first_start + 30.0)
    assert _spans(slices) == expected


def test_lesson_end_tail_becomes_silence_slices():
    slices = WordSlicer().slice([_w(0, 5)], 100.0)
    assert _spans(slices) == [(0, 15, False), (15, 43.333, True), (43.333, 71.667, True), (71.667, 100, True)]


def test_word_longer_than_max_duration_is_skipped():
    words = [_w(0, 5), _w(6, 40), _w(41, 45)]
    slices = WordSlicer().slice(words, 50.0)
    assert _spans(slices) == [(0, 15, False), (15, 31, True), (31, 50, False)]
    assert [w for s in slices for w in s.words] == [words[0], words[2]]


def test_word_that_does_not_fit_after_leading_silence_starts_its_own_slice():
    words = [_w(0, 5), _w(40, 65)]
    slices = WordSlicer().slice(words, 70.0)
    assert _spans(slices) == [(0, 15, False), (15, 30, True), (40, 70, False)]


def test_word_times_are_clamped_to_audio_duration():
    slices = WordSlicer().slice([_w(1, 2), _w(3, 12)], 10.0)
    assert _spans(slices) == [(0, 10, False)]
    assert slices[0].words[-1].end == 10.0


def _assert_invariants(slices, words, audio_duration, max_duration=30.0):
    eps = 1e-6
    for prev, nxt in zip(slices, slices[1:]):
        assert prev.end <= nxt.start + eps
    for s in slices:
        assert 0 < s.duration <= max_duration + eps
        assert 0 - eps <= s.start and s.end <= audio_duration + eps
        if s.is_silence:
            assert s.words == []
        else:
            assert s.words
            for w in s.words:
                assert s.start - eps <= w.start and w.end <= s.end + eps
    # Every input word is kept exactly once, in order (texts are unique in these tests)
    assert [w.word for s in slices for w in s.words] == [w.word for w in sorted(words, key=lambda w: w.start)]


def test_overlapping_words_do_not_break_invariants():
    spans = [(0, 5), (4.5, 12), (11.8, 20), (19.9, 29), (28.5, 33), (33.5, 40)]
    words = [_w(start, end, f" w{n}") for n, (start, end) in enumerate(spans)]
    slices = WordSlicer().slice(words, 42.0)
    _assert_invariants(slices, words, 42.0)


@pytest.mark.parametrize("seed", range(20))
def test_invariants_on_random_lessons(seed):
    rng = random.Random(seed)
    words, t = [], rng.uniform(0, 40)
    for n in range(300):
        start = t + rng.choice([0.0, 0.05, 0.2, 0.5, 1.2, 2.5, 8.0, 25.0, 45.0]) * rng.random()
        end = start + rng.uniform(0.1, 3.0)
        words.append(_w(start, end, f" w{n}"))
        t = end
    audio_duration = t + rng.uniform(0, 60)
    slices = WordSlicer().slice(words, audio_duration)
    _assert_invariants(slices, words, audio_duration)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_word_slicer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'dataset_builder.infrastructure.word_slicer'`

- [ ] **Step 3: Create the `Slice` model**

`src/dataset_builder/domain/slice.py`:

```python
from dataclasses import dataclass, field

from dataset_builder.domain.models import Word


@dataclass
class Slice:
    """A span of lesson audio and the words spoken in it; silence slices have no words."""
    start: float
    end: float
    words: list[Word] = field(default_factory=list)
    is_silence: bool = False

    @property
    def duration(self) -> float:
        return self.end - self.start
```

- [ ] **Step 4: Implement `WordSlicer`**

`src/dataset_builder/infrastructure/word_slicer.py`:

```python
import logging
import math

from dataset_builder.domain.models import Word
from dataset_builder.domain.slice import Slice

logger = logging.getLogger(__name__)


class WordSlicer:
    """
    Groups aligned words into slices of at most max_duration seconds.

    Each slice takes as many words as fit, then cuts in the middle of the latest gap >= primary_gap
    (else the latest >= fallback_gap, else the longest gap). A speech slice keeps at most max_edge_silence
    of silence on either side; the rest of a long silence becomes silence slices (if >= min_silence_sample).
    """

    def __init__(
        self,
        max_duration: float = 30.0,
        primary_gap: float = 2.0,
        fallback_gap: float = 1.0,
        max_edge_silence: float = 10.0,
        min_silence_sample: float = 2.0,
    ) -> None:
        self._max_duration = max_duration
        self._primary_gap = primary_gap
        self._fallback_gap = fallback_gap
        self._max_edge_silence = max_edge_silence
        self._min_silence_sample = min_silence_sample

    def slice(self, words: list[Word], audio_duration: float) -> list[Slice]:
        words = self._clean(words, audio_duration)
        if not words:
            return []

        slices: list[Slice] = []
        cursor = max(0.0, words[0].start - self._max_edge_silence)
        self._add_silence(slices, 0.0, cursor)

        i = 0
        while i < len(words):
            window_end = cursor + self._max_duration
            j = i
            while j < len(words) and words[j].end <= window_end:
                j += 1

            if j == i:
                # Leading silence leaves no room for the next word: start the slice at the word instead.
                cursor = words[i].start
                continue

            if j == len(words):
                end = min(words[-1].end + self._max_edge_silence, audio_duration, window_end)
                slices.append(Slice(start=cursor, end=end, words=words[i:]))
                self._add_silence(slices, end, audio_duration)
                break

            k = self._choose_gap(words, i, j)
            gap_start = words[k - 1].end
            gap_end = max(words[k].start, gap_start)
            if (gap_end - gap_start) / 2 <= self._max_edge_silence:
                end = next_start = min((gap_start + gap_end) / 2, window_end)
            else:
                end = min(gap_start + self._max_edge_silence, window_end)
                next_start = gap_end - self._max_edge_silence

            slices.append(Slice(start=cursor, end=end, words=words[i:k]))
            self._add_silence(slices, end, next_start)
            cursor = next_start
            i = k

        return slices

    def _clean(self, words: list[Word], audio_duration: float) -> list[Word]:
        """Sort words, clamp them to the audio and the previous word, and drop words that can never fit in a slice."""
        cleaned = []
        prev_end = 0.0
        for word in sorted(words, key=lambda w: w.start):
            # Overlapping aligner timings: a word may not start before the previous one ends
            start = min(max(word.start, prev_end), audio_duration)
            end = min(max(word.end, start), audio_duration)
            if end - start > self._max_duration:
                logger.warning(
                    "Skipping word %r longer than %.1fs (%.2f-%.2f)", word.word, self._max_duration, start, end
                )
                continue
            prev_end = end
            if (start, end) == (word.start, word.end):
                cleaned.append(word)
            else:
                cleaned.append(Word(word=word.word, start=start, end=end, probability=word.probability))
        return cleaned

    def _choose_gap(self, words: list[Word], i: int, j: int) -> int:
        """Return k such that the cut goes in the gap before words[k]; candidates are k in i+1..j."""
        # Round to ms to avoid float noise (e.g. 7.0 - 5.0 slightly below 2.0)
        gaps = [(k, round(max(words[k].start - words[k - 1].end, 0.0), 3)) for k in range(i + 1, j + 1)]
        for threshold in (self._primary_gap, self._fallback_gap):
            qualifying = [k for k, gap in gaps if gap >= threshold]
            if qualifying:
                return qualifying[-1]
        return max(gaps, key=lambda kg: (kg[1], kg[0]))[0]

    def _add_silence(self, slices: list[Slice], start: float, end: float) -> None:
        """Append [start, end] as equal silence slices of at most max_duration, if long enough."""
        length = end - start
        if length < self._min_silence_sample:
            return
        parts = math.ceil(round(length / self._max_duration, 6))
        bounds = [start + part * length / parts for part in range(parts)] + [end]
        for part_start, part_end in zip(bounds, bounds[1:]):
            slices.append(Slice(start=part_start, end=part_end, is_silence=True))
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_word_slicer.py -v`
Expected: all PASS. If an expected span in a test seems wrong, re-derive it by hand from the spec's algorithm before changing code or test — the expected values were derived from the spec.

- [ ] **Step 6: Commit**

```bash
git add src/dataset_builder/domain/slice.py src/dataset_builder/infrastructure/word_slicer.py tests/test_word_slicer.py
git commit -m "feat: add WordSlicer for Parakeet 30s slices cut at silences

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Model-agnostic DatasetGenerator, Whisper constructor params, injected output path

**Files:**
- Modify: `src/dataset_builder/domain/dataset_generator.py`
- Modify: `src/dataset_builder/infrastructure/whisper_dataset_generator.py` (class `__init__` and `prepare_training_dataset`)
- Modify: `src/dataset_builder/services/processor.py`
- Modify: `src/dataset_builder/infrastructure/dependency_injection.py`
- Test: `tests/test_dependency_injection.py`

**Interfaces:**
- Produces:
  - `DatasetGenerator.prepare_training_dataset(segments: list[Segment], audio_file: str, metadata: dict, copy_metadata_fields: list[str]) -> Dataset | None`
  - `WhisperDatasetGenerator(normalizer: TextNormalizer | None = None, slice_length: int = 30, per_sample_quality_threshold: float = 0, per_segment_quality_threshold: float = 0)` (no-arg construction still works — existing tests rely on it).
  - `LessonProcessor(reader, json_parser, vtt_parser, segment_parser, dataset_generator, dataset_manager, config, output_path: str)`, stored as `self._output_path`.
  - `DependenciesContainer.processor` passes `output_path=config.provided.output_dataset_path`.

- [ ] **Step 1: Write the failing test**

`tests/test_dependency_injection.py`:

```python
from dependency_injector import providers

from dataset_builder.infrastructure.dependency_injection import DependenciesContainer
from dataset_builder.infrastructure.whisper_dataset_generator import WhisperDatasetGenerator


def _processor(container):
    # Avoid creating an AWS session in tests
    container.reader.override(providers.Object(None))
    return container.processor()


def test_whisper_processor_writes_to_training_output_path():
    container = DependenciesContainer()
    processor = _processor(container)
    assert processor._output_path == container.config().output_dataset_path
    assert isinstance(processor._dataset_generator, WhisperDatasetGenerator)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dependency_injection.py -v`
Expected: FAIL with `AttributeError: 'LessonProcessor' object has no attribute '_output_path'`

- [ ] **Step 3: Change the ABC**

Replace the body of `src/dataset_builder/domain/dataset_generator.py` with:

```python
from abc import ABC, abstractmethod

from datasets import Dataset
from stable_whisper.result import Segment


class DatasetGenerator(ABC):
    @abstractmethod
    def prepare_training_dataset(
        self,
        segments: list[Segment],
        audio_file: str,
        metadata: dict,
        copy_metadata_fields: list[str],
    ) -> Dataset | None:
        """Prepare a training dataset from aligned segments and their audio."""
        ...
```

- [ ] **Step 4: Move Whisper parameters to the constructor**

In `whisper_dataset_generator.py`, replace:

```python
class WhisperDatasetGenerator(DatasetGenerator):
    def __init__(self) -> None:
        self._sample_rate = WHISPER_EXPECTED_SAMPLE_RATE    
```

with:

```python
class WhisperDatasetGenerator(DatasetGenerator):
    def __init__(
        self,
        normalizer: TextNormalizer | None = None,
        slice_length: int = 30,
        per_sample_quality_threshold: float = 0,
        per_segment_quality_threshold: float = 0,
    ) -> None:
        self._sample_rate = WHISPER_EXPECTED_SAMPLE_RATE
        self._normalizer = normalizer or TextNormalizer()
        self._slice_length = slice_length
        self._per_sample_quality_threshold = per_sample_quality_threshold
        self._per_segment_quality_threshold = per_segment_quality_threshold
```

In `_generate_examples_from_slices`, replace `normalize_asr_text(segment["text"])` with `self._normalizer.normalize(segment["text"])`.

Replace the signature of `prepare_training_dataset`:

```python
    def prepare_training_dataset(
        self,
        slice_length: int = 30,
        segments: list[Segment] = None,
        audio_file: str = None,
        per_sample_quality_threshold: float = 0,
        per_segment_quality_threshold: float = 0,
        metadata: dict = None,
        copy_metadata_fields: list[str] = [],
        ) -> Dataset:
```

with:

```python
    def prepare_training_dataset(
        self,
        segments: list[Segment],
        audio_file: str,
        metadata: dict,
        copy_metadata_fields: list[str],
    ) -> Dataset | None:
```

and add as the first lines of its body (right after the docstring), so the rest of the method is unchanged:

```python
        slice_length = self._slice_length
        per_sample_quality_threshold = self._per_sample_quality_threshold
        per_segment_quality_threshold = self._per_segment_quality_threshold
```

- [ ] **Step 5: Inject the output path into `LessonProcessor`**

In `src/dataset_builder/services/processor.py`:

Add `output_path: str,` as the last `__init__` parameter (after `config: Config,`) and `self._output_path = output_path` after `self._config = config`.

Replace the generator call:

```python
                        dataset = self._dataset_generator.prepare_training_dataset(
                            slice_length=30,
                            segments=segment_result.segments,
                            audio_file=str(wav_path),
                            per_sample_quality_threshold=0,
                            per_segment_quality_threshold=0,
                            metadata={"source_id": id},
                            copy_metadata_fields=["source_id"],
                        )
```

with:

```python
                        dataset = self._dataset_generator.prepare_training_dataset(
                            segments=segment_result.segments,
                            audio_file=str(wav_path),
                            metadata={"source_id": id},
                            copy_metadata_fields=["source_id"],
                        )
```

Replace `self._config.output_dataset_path` with `self._output_path` in both places (the commented-out block and the `save_to_disk` call).

- [ ] **Step 6: Pass the output path in the container**

In `dependency_injection.py`, add `output_path=config.provided.output_dataset_path,` to the `processor = providers.Singleton(LessonProcessor, ...)` arguments, after `config=config,`.

- [ ] **Step 7: Run all tests**

Run: `uv run pytest tests -v`
Expected: all PASS.

- [ ] **Step 8: Commit**

```bash
git add src/dataset_builder/domain/dataset_generator.py src/dataset_builder/infrastructure/whisper_dataset_generator.py src/dataset_builder/services/processor.py src/dataset_builder/infrastructure/dependency_injection.py tests/test_dependency_injection.py
git commit -m "refactor: model-agnostic DatasetGenerator and injected output path

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: ParakeetDatasetGenerator

**Files:**
- Create: `src/dataset_builder/infrastructure/parakeet_dataset_generator.py`
- Test: `tests/test_parakeet_dataset_generator.py`

**Interfaces:**
- Consumes: `WordSlicer.slice(words, audio_duration) -> list[Slice]` (Task 2), `TextNormalizer.normalize(text) -> str` (Task 1), `DatasetGenerator` ABC (Task 3). Segments are `stable_whisper.result.Segment` whose `.words` are `WordTiming(word, start, end, probability)`; word text carries its leading space (e.g. `" שלום"`), so slice text is `"".join(w.word ...)`.
- Produces: `ParakeetDatasetGenerator(slicer: WordSlicer, normalizer: TextNormalizer)` with attributes `_slicer`, `_normalizer`; module constant `PARAKEET_SAMPLE_RATE = 16000`.

- [ ] **Step 1: Write the failing tests**

`tests/test_parakeet_dataset_generator.py`:

```python
import io
import math
import struct
import wave

from datasets import Audio
from pydub import AudioSegment
from stable_whisper.result import Segment, WordTiming

from dataset_builder.infrastructure.parakeet_dataset_generator import ParakeetDatasetGenerator
from dataset_builder.infrastructure.text_normalizer import TextNormalizer
from dataset_builder.infrastructure.word_slicer import WordSlicer


def _write_wav(path, seconds: float, sample_rate: int = 16000, channels: int = 1) -> str:
    frames = b"".join(
        struct.pack("<h", int(3000 * math.sin(2 * math.pi * 440 * n / sample_rate))) * channels
        for n in range(int(seconds * sample_rate))
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames)
    return str(path)


def _segment(*words: tuple[str, float, float]) -> Segment:
    return Segment(words=[WordTiming(word=w, start=s, end=e, probability=0.9) for w, s, e in words])


def _generator() -> ParakeetDatasetGenerator:
    return ParakeetDatasetGenerator(slicer=WordSlicer(), normalizer=TextNormalizer(excluded_chars="<>|"))


def test_builds_speech_and_silence_rows(tmp_path):
    audio_file = _write_wav(tmp_path / "lesson.wav", 40.0)
    segments = [
        _segment((" שלום", 1.0, 2.0), (" עולם|", 2.1, 3.0)),
        _segment((" מה", 35.0, 36.0), (" נשמע?", 36.1, 37.0)),
    ]

    ds = _generator().prepare_training_dataset(segments, audio_file, {"source_id": "123"}, ["source_id"])

    assert ds["text"] == ["שלום עולם", "", "מה נשמע?"]
    meta = ds["metadata"]
    assert [round(m["seek"], 3) for m in meta] == [0.0, 13.0, 25.0]
    assert [round(m["duration"], 3) for m in meta] == [13.0, 12.0, 15.0]
    assert [m["is_silence"] for m in meta] == [False, True, False]
    assert [m["has_prev"] for m in meta] == [False, True, True]
    assert [m["prev_transcript"] for m in meta] == ["", "שלום עולם", ""]
    assert all(m["source_id"] == "123" for m in meta)
    assert meta[1]["quality_score"] == 0.0
    assert abs(meta[0]["quality_score"] - 0.9) < 1e-6


def test_audio_is_16k_mp3_matching_duration(tmp_path):
    audio_file = _write_wav(tmp_path / "lesson.wav", 40.0)
    segments = [_segment((" שלום", 1.0, 2.0)), _segment((" עולם", 35.0, 36.0))]

    ds = _generator().prepare_training_dataset(segments, audio_file, {"source_id": "1"}, ["source_id"])

    assert ds.features["audio"].sampling_rate == 16000
    ds = ds.cast_column("audio", Audio(decode=False))
    for row in ds:
        clip = AudioSegment.from_file(io.BytesIO(row["audio"]["bytes"]), format="mp3")
        assert clip.frame_rate == 16000
        assert abs(len(clip) / 1000 - row["metadata"]["duration"]) < 0.1


def test_rejects_non_16k_wav(tmp_path):
    audio_file = _write_wav(tmp_path / "lesson.wav", 5.0, sample_rate=44100)
    segments = [_segment((" שלום", 1.0, 2.0))]

    assert _generator().prepare_training_dataset(segments, audio_file, {"source_id": "1"}, ["source_id"]) is None


def test_no_words_gives_none(tmp_path):
    audio_file = _write_wav(tmp_path / "lesson.wav", 5.0)

    assert _generator().prepare_training_dataset([], audio_file, {"source_id": "1"}, ["source_id"]) is None
```

Expected rows for `test_builds_speech_and_silence_rows` (derived from the spec): cursor 0; window to 30 holds the first two words; the gap after them (3→35, 32s) is the only candidate; half > 10s so the slice ends at 13, the next starts at 25, and `[13, 25]` (12s) is a silence slice; the last slice is `[25, min(37+10, 40, 55)] = [25, 40]`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_parakeet_dataset_generator.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'dataset_builder.infrastructure.parakeet_dataset_generator'`

- [ ] **Step 3: Implement the generator**

`src/dataset_builder/infrastructure/parakeet_dataset_generator.py`:

```python
import io
import logging
import uuid
import wave
from typing import Iterator

import numpy as np
from datasets import (
    Audio as AudioColumnType,
    Dataset,
    Features,
    Value as ValueColumnType,
)
from pydub import AudioSegment
from stable_whisper.result import Segment

from dataset_builder.domain.dataset_generator import DatasetGenerator
from dataset_builder.domain.models import Word
from dataset_builder.domain.slice import Slice
from dataset_builder.infrastructure.text_normalizer import TextNormalizer
from dataset_builder.infrastructure.word_slicer import WordSlicer

logger = logging.getLogger(__name__)

PARAKEET_SAMPLE_RATE = 16000

DATASET_FEATURES = Features(
    {
        "audio": AudioColumnType(sampling_rate=PARAKEET_SAMPLE_RATE),
        "text": ValueColumnType(dtype="string"),
        "metadata": {
            "seek": ValueColumnType(dtype="float32"),
            "duration": ValueColumnType(dtype="float32"),
            "source": ValueColumnType(dtype="string"),
            "source_id": ValueColumnType(dtype="string"),
            "entry_id": ValueColumnType(dtype="string"),
            "quality_score": ValueColumnType(dtype="float32"),
            "is_silence": ValueColumnType(dtype="bool"),
            "prev_transcript": ValueColumnType(dtype="string"),
            "has_prev": ValueColumnType(dtype="bool"),
        },
    }
)


class ParakeetDatasetGenerator(DatasetGenerator):
    """Builds plain-text samples of at most 30s (no timestamp tokens) for Parakeet fine-tuning."""

    def __init__(self, slicer: WordSlicer, normalizer: TextNormalizer) -> None:
        self._slicer = slicer
        self._normalizer = normalizer

    def prepare_training_dataset(
        self,
        segments: list[Segment],
        audio_file: str,
        metadata: dict,
        copy_metadata_fields: list[str],
    ) -> Dataset | None:
        words = [
            Word(word=w.word, start=w.start, end=w.end, probability=w.probability)
            for segment in segments
            for w in (segment.words or [])
        ]
        try:
            with wave.open(str(audio_file), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (PARAKEET_SAMPLE_RATE, 1, 2):
                    raise ValueError(
                        f"expected 16 kHz mono 16-bit WAV, got {wav.getframerate()} Hz, "
                        f"{wav.getnchannels()} channel(s), {8 * wav.getsampwidth()} bit"
                    )
                audio_duration = wav.getnframes() / PARAKEET_SAMPLE_RATE
                slices = self._slicer.slice(words, audio_duration)
                examples = list(self._generate_examples(slices, wav, metadata, copy_metadata_fields))
        except Exception as e:
            logger.error("Error processing %s: %s", audio_file, e)
            return None

        if not examples:
            return None
        return Dataset.from_list(examples, features=DATASET_FEATURES)

    def _generate_examples(
        self, slices: list[Slice], wav: wave.Wave_read, metadata: dict, copy_metadata_fields: list[str]
    ) -> Iterator[dict]:
        source_id = metadata.get("source_id", "unknown")
        entry_id = metadata.get("source_entry_id", str(uuid.uuid4()))
        prev_text = None
        for slice in slices:
            try:
                text = "" if slice.is_silence else self._normalizer.normalize("".join(w.word for w in slice.words)).strip()
                example = {
                    "audio": {"bytes": self._read_mp3(wav, slice), "path": entry_id},
                    "text": text,
                    "metadata": {
                        "seek": slice.start,
                        "duration": slice.duration,
                        "source": source_id,
                        "source_id": source_id,
                        "entry_id": entry_id,
                        "quality_score": self._quality_score(slice),
                        "is_silence": slice.is_silence,
                        "prev_transcript": prev_text or "",
                        "has_prev": prev_text is not None,
                    },
                }
                for field_to_copy in copy_metadata_fields:
                    example["metadata"][field_to_copy] = metadata.get(field_to_copy)
            except Exception as e:
                logger.error("Error processing slice %.2f-%.2f in %s: %s", slice.start, slice.end, source_id, e)
                prev_text = None
                continue
            yield example
            prev_text = text

    def _read_mp3(self, wav: wave.Wave_read, slice: Slice) -> bytes:
        wav.setpos(int(round(slice.start * PARAKEET_SAMPLE_RATE)))
        frames = wav.readframes(int(round(slice.duration * PARAKEET_SAMPLE_RATE)))
        segment = AudioSegment(data=frames, sample_width=2, frame_rate=PARAKEET_SAMPLE_RATE, channels=1)
        buffer = io.BytesIO()
        segment.export(buffer, format="mp3")
        return buffer.getvalue()

    def _quality_score(self, slice: Slice) -> float:
        return float(np.median([w.probability for w in slice.words])) if slice.words else 0.0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_parakeet_dataset_generator.py -v`
Expected: all PASS. (Requires `ffmpeg` on `PATH` for MP3 encoding — see CLAUDE.md prerequisites.)

- [ ] **Step 5: Run all tests**

Run: `uv run pytest tests -v`
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add src/dataset_builder/infrastructure/parakeet_dataset_generator.py tests/test_parakeet_dataset_generator.py
git commit -m "feat: add ParakeetDatasetGenerator

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Config, ParakeetContainer, entry point, docs

**Files:**
- Modify: `src/dataset_builder/config.py`
- Modify: `src/dataset_builder/infrastructure/dependency_injection.py`
- Create: `parakeet_main.py`
- Modify: `CLAUDE.md`
- Test: `tests/test_dependency_injection.py`

**Interfaces:**
- Consumes: `WordSlicer` (Task 2), `TextNormalizer` (Task 1), `ParakeetDatasetGenerator` (Task 4), `LessonProcessor(..., output_path)` (Task 3), `filter_new_ids(ids, progress_file, failed_file)`, `save_progress(ids, duration, progress_file)`, `save_failed_ids(ids, failed_file)`.
- Produces: `Config` fields `output_parakeet_dataset_path: str`, `parakeet_max_duration: float`, `parakeet_primary_gap: float`, `parakeet_fallback_gap: float`, `parakeet_max_edge_silence: float`, `parakeet_min_silence_sample: float`, `parakeet_excluded_chars: str`; `ParakeetContainer` with providers `text_normalizer`, `word_slicer`, `dataset_generator`, `processor`.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_dependency_injection.py`:

```python
from dataset_builder.infrastructure.dependency_injection import ParakeetContainer
from dataset_builder.infrastructure.parakeet_dataset_generator import ParakeetDatasetGenerator


def test_parakeet_container_wires_parakeet_generator():
    container = ParakeetContainer()
    processor = _processor(container)
    config = container.config()
    generator = processor._dataset_generator
    assert processor._output_path == config.output_parakeet_dataset_path
    assert isinstance(generator, ParakeetDatasetGenerator)
    assert generator._slicer._max_duration == config.parakeet_max_duration
    assert generator._slicer._max_edge_silence == config.parakeet_max_edge_silence
    assert generator._normalizer.normalize("a|b") == "ab"


def test_parakeet_container_does_not_change_whisper_container():
    assert isinstance(_processor(DependenciesContainer())._dataset_generator, WhisperDatasetGenerator)
```

(Move the two new imports to the top of the file with the others.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dependency_injection.py -v`
Expected: FAIL with `ImportError: cannot import name 'ParakeetContainer'`

- [ ] **Step 3: Add config fields**

In `src/dataset_builder/config.py`, add after `output_evaluation_path`:

```python
    output_parakeet_dataset_path: str = field(default_factory=lambda: os.getenv("OUTPUT_PARAKEET_DATASET_PATH", "output/parakeet_dataset"))
    parakeet_max_duration: float = field(default_factory=lambda: float(os.getenv("PARAKEET_MAX_DURATION", "30.0")))
    parakeet_primary_gap: float = field(default_factory=lambda: float(os.getenv("PARAKEET_PRIMARY_GAP", "2.0")))
    parakeet_fallback_gap: float = field(default_factory=lambda: float(os.getenv("PARAKEET_FALLBACK_GAP", "1.0")))
    parakeet_max_edge_silence: float = field(default_factory=lambda: float(os.getenv("PARAKEET_MAX_EDGE_SILENCE", "10.0")))
    parakeet_min_silence_sample: float = field(default_factory=lambda: float(os.getenv("PARAKEET_MIN_SILENCE_SAMPLE", "2.0")))
    parakeet_excluded_chars: str = field(default_factory=lambda: os.getenv("PARAKEET_EXCLUDED_CHARS", "<>|"))
```

- [ ] **Step 4: Add `ParakeetContainer`**

In `dependency_injection.py`, add imports:

```python
from dataset_builder.infrastructure.parakeet_dataset_generator import ParakeetDatasetGenerator
from dataset_builder.infrastructure.text_normalizer import TextNormalizer
from dataset_builder.infrastructure.word_slicer import WordSlicer
```

and at the end of the file:

```python
class ParakeetContainer(DependenciesContainer):
    """Same S3/parsing/alignment providers as DependenciesContainer, with the Parakeet generator and output path."""

    text_normalizer = providers.Singleton(
        TextNormalizer,
        excluded_chars=DependenciesContainer.config.provided.parakeet_excluded_chars,
    )

    word_slicer = providers.Singleton(
        WordSlicer,
        max_duration=DependenciesContainer.config.provided.parakeet_max_duration,
        primary_gap=DependenciesContainer.config.provided.parakeet_primary_gap,
        fallback_gap=DependenciesContainer.config.provided.parakeet_fallback_gap,
        max_edge_silence=DependenciesContainer.config.provided.parakeet_max_edge_silence,
        min_silence_sample=DependenciesContainer.config.provided.parakeet_min_silence_sample,
    )

    dataset_generator = providers.Singleton(
        ParakeetDatasetGenerator,
        slicer=word_slicer,
        normalizer=text_normalizer,
    )

    processor = providers.Singleton(
        LessonProcessor,
        reader=DependenciesContainer.reader,
        json_parser=DependenciesContainer.json_parser,
        vtt_parser=DependenciesContainer.vtt_parser,
        segment_parser=DependenciesContainer.segment_parser,
        dataset_generator=dataset_generator,
        dataset_manager=DependenciesContainer.dataset_manager,
        config=DependenciesContainer.config,
        output_path=DependenciesContainer.config.provided.output_parakeet_dataset_path,
    )
```

`processor` must be redeclared: the inherited one points at the parent's `dataset_generator` provider.

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_dependency_injection.py -v`
Expected: all PASS. If `test_parakeet_container_wires_parakeet_generator` fails by trying to create a boto3 session, the override of `reader` did not reach the redeclared `processor`. Fix the container (not the test) so that `ParakeetContainer().reader.override(...)` affects `processor` — e.g. check `container.processor.kwargs["reader"] is container.reader` — then re-run.

- [ ] **Step 6: Create `parakeet_main.py`**

```python
import argparse
import logging
import sys
from pathlib import Path

from dataset_builder.infrastructure.dependency_injection import ParakeetContainer
from dataset_builder.services.progress_tracker import filter_new_ids, save_failed_ids, save_progress

PROGRESS_FILE = Path("progress_parakeet.json")
FAILED_FILE = Path("failed_parakeet.json")

sys.stderr.reconfigure(encoding="utf-8")

_log_format = "%(asctime)s %(levelname)s %(message)s"
logging.basicConfig(level=logging.INFO, format=_log_format)
_file_handler = logging.FileHandler("parakeet_dataset_builder.log", encoding="utf-8")
_file_handler.setFormatter(logging.Formatter(_log_format))
logging.getLogger().addHandler(_file_handler)


def _format_duration(total_seconds: float) -> str:
    hours, remainder = divmod(int(total_seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main():
    parser = argparse.ArgumentParser(description="Build Parakeet training dataset from S3 lessons")
    parser.add_argument("--limit", type=int, default=None, help="Max number of new IDs to process per batch")
    args = parser.parse_args()

    container = ParakeetContainer()
    reader = container.reader()
    ids = reader.list_ids()
    ids = filter_new_ids(ids, PROGRESS_FILE, FAILED_FILE)

    if args.limit is not None:
        ids = ids[:args.limit]

    processor = container.processor()
    results = processor.process(ids)

    total_samples = 0
    total_duration = 0.0
    silence_samples = 0
    silence_duration = 0.0
    total_files = 0
    issues = []

    for lesson in results:
        if lesson.skip_reason:
            issues.append((lesson.id, lesson.skip_reason))
            continue
        if lesson.segment_result and lesson.segment_result.mismatch_info:
            issues.append((lesson.id, lesson.segment_result.mismatch_info))
        if lesson.dataset:
            total_files += 1
            for meta in lesson.dataset["metadata"]:
                total_samples += 1
                total_duration += meta["duration"]
                if meta["is_silence"]:
                    silence_samples += 1
                    silence_duration += meta["duration"]

    print(f"\n=== Parakeet Dataset Summary ===")
    print(f"  files    : {total_files}")
    print(f"  samples  : {total_samples}")
    print(f"  duration : {_format_duration(total_duration)}")
    print(f"  silence  : {silence_samples} samples, {_format_duration(silence_duration)}")
    if issues:
        print(f"  issues ({len(issues)}):")
        for lesson_id, info in issues:
            print(f"    [{lesson_id}] {info}")
    else:
        print(f"  issues   : none")

    processed_ids = [lesson.id for lesson in results if lesson.segment_result is not None]
    save_progress(processed_ids, int(total_duration), PROGRESS_FILE)

    failed_ids = [lesson.id for lesson in results if lesson.skip_reason]
    if failed_ids:
        save_failed_ids(failed_ids, FAILED_FILE)


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: Smoke-check the entry point imports**

Run: `uv run python -c "import parakeet_main"`
Expected: no output, exit code 0 (creates/opens `parakeet_dataset_builder.log`; that file is a runtime artifact — check `.gitignore` covers `*.log` with `git check-ignore parakeet_dataset_builder.log`; if not ignored, add `parakeet_dataset_builder.log`, `progress_parakeet.json` and `failed_parakeet.json` next to the existing equivalents in `.gitignore`).

- [ ] **Step 8: Update `CLAUDE.md`**

Make these edits:

1. In **Project Overview**, change "has two pipelines" to "has three pipelines" and add after item 2:

```markdown
3. **Parakeet training pipeline** (`parakeet_main.py`) — same S3 inputs and alignment as the training pipeline, but produces plain-text samples of at most 30s (no timestamp tokens) for NeMo Parakeet fine-tuning. Cuts in the middle of the latest silence ≥ 2s (else ≥ 1s, else the longest); silences longer than 20s keep 10s on each side and the rest becomes text-free `is_silence` samples.
```

2. In **Commands**, after the evaluation command add:

```bash
# Build Parakeet training dataset
uv run python parakeet_main.py

# Run tests
uv run pytest tests
```

3. In **Structure**, add under `domain/`: `│   ├── slice.py                   # Slice (Parakeet slicing unit)`; under `infrastructure/`:

```
│   ├── text_normalizer.py         # TextNormalizer (ASR text cleanup, configurable excluded chars)
│   ├── word_slicer.py             # WordSlicer (Parakeet ≤30s cut points)
│   ├── parakeet_dataset_generator.py # ParakeetDatasetGenerator (plain-text slices)
```

and change the `dependency_injection.py` line comment to `# DI containers (DependenciesContainer, ParakeetContainer)`.

4. In **Output Paths**, add: ``- `output/parakeet_dataset` — Parakeet training dataset (Arrow format); progress in `progress_parakeet.json` / `failed_parakeet.json` ``

5. In **HuggingFace Upload**, add:

```bash
# Upload Parakeet training dataset (with train/test split)
uv run python -m dataset_builder.infrastructure.hf_dataset_manager \
  --dataset-path output/parakeet_dataset \
  --repo-id portal-daf-yomi/portal-daf-yomi-parakeet-training --test-size 0.1
```

6. In **Key Concepts**, add: ``- **Parakeet training**: NeMo `speech_to_text_finetune.py` with the HF config (`audio_key: audio.array`, `text_key: text`); set `normalize_text: false` to keep punctuation and keep `max_duration` ≥ 30``

- [ ] **Step 9: Run all tests**

Run: `uv run pytest tests -v`
Expected: all PASS.

- [ ] **Step 10: Commit**

```bash
git add src/dataset_builder/config.py src/dataset_builder/infrastructure/dependency_injection.py parakeet_main.py CLAUDE.md tests/test_dependency_injection.py
git add .gitignore  # only if changed in Step 7
git commit -m "feat: add Parakeet pipeline entry point and DI container

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

- [ ] **Step 11: Real-data check (needs AWS `portal` profile; ask the user before running)**

Run: `uv run python parakeet_main.py --limit 1`
Expected: summary with ≥1 file, samples > 0, `output/parakeet_dataset` written. Then inspect:

```bash
uv run python -c "from datasets import load_from_disk; ds = load_from_disk('output/parakeet_dataset'); print(ds); m = ds['metadata']; print(max(x['duration'] for x in m), sum(x['is_silence'] for x in m)); print(ds[0]['text'][:200])"
```

Expected: max duration ≤ 30, text is Hebrew with punctuation and no `<|` tokens.
Note: this run writes `progress_parakeet.json`; delete that entry (or the file) if the user wants the lesson re-processed in the full run.
