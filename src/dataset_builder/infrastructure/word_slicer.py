import logging
import math

from dataset_builder.domain.models import Word
from dataset_builder.domain.slice import Slice

logger = logging.getLogger(__name__)


class WordSlicer:
    """
    Groups aligned words into slices of at most max_duration seconds.

    Each slice takes as many words as fit, then cuts in the middle of the latest gap >= primary_gap
    (else the latest >= fallback_gap, else the longest gap), considering only cuts that leave a slice of at
    least min_slice_duration (all cuts if none does). A speech slice keeps at most max_edge_silence
    of silence on either side; the rest of a long silence becomes silence slices (if >= min_silence_sample).
    """

    def __init__(
        self,
        max_duration: float = 30.0,
        primary_gap: float = 1.0,
        fallback_gap: float = 0.5,
        max_edge_silence: float = 10.0,
        min_silence_sample: float = 2.0,
        min_slice_duration: float = 5.0,
    ) -> None:
        self._max_duration = max_duration
        self._primary_gap = primary_gap
        self._fallback_gap = fallback_gap
        self._max_edge_silence = max_edge_silence
        self._min_silence_sample = min_silence_sample
        self._min_slice_duration = min_slice_duration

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

            k = self._choose_gap(words, i, j, cursor, window_end)
            end, next_start = self._cut(words, k, window_end)

            slices.append(Slice(start=cursor, end=end, words=words[i:k]))
            self._add_silence(slices, end, next_start)
            cursor = next_start
            i = k

        return slices

    def _clean(self, words: list[Word], audio_duration: float) -> list[Word]:
        """Clamp words to the audio and the previous word, and drop words that can never fit in a slice.

        Words stay in transcript order: sorting by start would reorder the text when aligner timings overlap.
        """
        cleaned = []
        prev_end = 0.0
        for word in words:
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

    def _cut(self, words: list[Word], k: int, window_end: float) -> tuple[float, float]:
        """End of the current slice and start of the next one for a cut in the gap before words[k]."""
        gap_start = words[k - 1].end
        gap_end = max(words[k].start, gap_start)
        # Cut in the middle, but never keep more than max_edge_silence on either side or pass the window;
        # whatever lies between end and next_start is left to _add_silence.
        end = min((gap_start + gap_end) / 2, gap_start + self._max_edge_silence, window_end)
        next_start = max(end, gap_end - self._max_edge_silence)
        return end, next_start

    def _choose_gap(self, words: list[Word], i: int, j: int, cursor: float, window_end: float) -> int:
        """Return k such that the cut goes in the gap before words[k]; candidates are k in i+1..j."""
        candidates = [
            k for k in range(i + 1, j + 1)
            if self._cut(words, k, window_end)[0] - cursor >= self._min_slice_duration
        ] or list(range(i + 1, j + 1))
        # Round to ms to avoid float noise (e.g. 7.0 - 5.0 slightly below 2.0)
        gaps = [(k, round(max(words[k].start - words[k - 1].end, 0.0), 3)) for k in candidates]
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
