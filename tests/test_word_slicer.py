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


def test_late_one_second_gap_beats_earlier_longer_gap():
    words = [_w(0, 8), _w(10.5, 15), _w(15.1, 22), _w(23.2, 29), _w(29.1, 40)]
    slices = WordSlicer().slice(words, 45.0)
    # gaps 2.5s (8-10.5) and 1.2s (22-23.2) are both >= 1s: the latest wins
    assert _spans(slices) == [(0, 22.6, False), (22.6, 45, False)]


def test_fallback_half_second_gap_used_when_no_primary_gap():
    words = [_w(0, 8), _w(8.9, 15), _w(15.1, 22), _w(22.6, 29), _w(29.1, 40)]
    slices = WordSlicer().slice(words, 45.0)
    # no gap >= 1s; gaps 0.9s and 0.6s are both >= 0.5s: the latest wins over the longest
    assert _spans(slices) == [(0, 22.3, False), (22.3, 45, False)]


def test_longest_gap_used_when_no_fallback_gap():
    words = [_w(0, 10), _w(10.3, 20), _w(20.4, 29), _w(29.1, 40)]
    slices = WordSlicer().slice(words, 40.0)
    assert _spans(slices) == [(0, 20.2, False), (20.2, 40, False)]


def test_cut_leaving_less_than_min_slice_duration_is_not_chosen():
    words = [_w(0.3, 1.5), _w(2.7, 10), _w(10.2, 20), _w(20.6, 29), _w(29.2, 35)]
    slices = WordSlicer().slice(words, 40.0)
    # the 1.2s gap after the first word would leave a 2.1s slice; the 0.6s gap at 20-20.6 is used instead
    assert _spans(slices) == [(0, 20.3, False), (20.3, 40, False)]


def test_longest_gap_among_cuts_leaving_min_slice_duration():
    words = [_w(0.3, 1.5), _w(2.7, 10), _w(10.3, 20), _w(20.4, 29), _w(29.1, 35)]
    slices = WordSlicer().slice(words, 40.0)
    # 1.2s gap excluded (2.1s slice); no other gap >= 0.5s, so the longest allowed one (0.4s) wins
    assert _spans(slices) == [(0, 20.2, False), (20.2, 40, False)]


def test_all_cuts_considered_when_none_leaves_min_slice_duration():
    words = [_w(0, 1), _w(1.5, 2), _w(3.5, 33)]
    slices = WordSlicer().slice(words, 33.5)
    assert _spans(slices) == [(0, 2.75, False), (3.5, 33.5, False)]


def test_min_slice_duration_is_configurable():
    words = [_w(0.3, 1.5), _w(2.7, 10), _w(10.2, 20), _w(20.6, 29), _w(29.2, 35)]
    slices = WordSlicer(min_slice_duration=0.0).slice(words, 40.0)
    assert _spans(slices)[0] == (0, 2.1, False)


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
    # audio ends exactly at word end + max_edge_silence, so there is no tail silence
    slices = WordSlicer().slice([_w(first_start, first_start + 2)], first_start + 12.0)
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
    # Every input word is kept exactly once, in transcript order (texts are unique in these tests)
    assert [w.word for s in slices for w in s.words] == [w.word for w in words]


def test_words_keep_transcript_order_when_aligner_starts_are_out_of_order():
    words = [_w(0, 5, " a"), _w(4, 6, " b"), _w(3, 4, " c"), _w(5.5, 5.6, " d")]
    slices = WordSlicer().slice(words, 10.0)
    assert [w.word for s in slices for w in s.words] == [" a", " b", " c", " d"]


def test_clamped_cut_keeps_at_most_max_edge_silence_before_next_slice():
    words = [_w(0, 29.9), _w(49.8, 55)]
    slices = WordSlicer().slice(words, 55.0)
    # the gap's middle (39.85) is past the 30s window, so the cut is clamped to 30; the next speech slice
    # still starts only 10s before its first word and the rest of the gap becomes a silence slice
    assert _spans(slices) == [(0, 30, False), (30, 39.8, True), (39.8, 55, False)]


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
