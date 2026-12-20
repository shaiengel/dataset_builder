from dataset_builder.infrastructure.whisper_dataset_generator import WhisperDatasetGenerator


def _seg(start: float, end: float, text: str, scores: list[float] | None = None) -> dict:
    return {"start": start, "end": end, "text": text, "word_scores": scores if scores is not None else [1.0]}


def _merge(segments: list[dict], **kwargs) -> list[dict]:
    slices = [{"seek": 0.0, "segments": segments}]
    return WhisperDatasetGenerator()._merge_slice_segments(slices, **kwargs)[0]["segments"]


def _texts(segments: list[dict]) -> list[str]:
    return [seg.get("text") for seg in segments]


def test_boundary_after_sentence_end_kept_with_zero_gap():
    for mark in [".", "?", "!"]:
        result = _merge([_seg(0.0, 2.0, f" אמר רבא{mark}"), _seg(2.0, 4.0, " מאי טעמא,")])
        assert _texts(result) == [f" אמר רבא{mark}", " מאי טעמא,"]


def test_boundary_after_sentence_end_with_closing_quote_kept():
    for ending in ['הן."', "הן.”", "הן.״", "הן.'", "הן.’", "הן.)", "הן. "]:
        result = _merge([_seg(0.0, 2.0, f" {ending}"), _seg(2.1, 4.0, " מאי טעמא,")])
        assert len(result) == 2, ending


def test_boundary_after_comma_kept_at_pause():
    result = _merge([_seg(0.0, 2.0, " אמר רבא,"), _seg(2.3, 4.0, " מאי טעמא,")])
    assert _texts(result) == [" אמר רבא,", " מאי טעמא,"]


def test_segments_joined_across_comma_without_pause():
    result = _merge([_seg(0.0, 2.0, " אמר רבא,", [0.1]), _seg(2.1, 4.0, " מאי טעמא.", [0.2])])
    assert result == [_seg(0.0, 4.0, " אמר רבא, מאי טעמא.", [0.1, 0.2])]


def test_segments_without_punctuation_joined_without_pause():
    result = _merge([_seg(0.0, 2.0, " אמר רבא"), _seg(2.1, 4.0, " מאי טעמא")])
    assert _texts(result) == [" אמר רבא מאי טעמא"]


def test_boundary_at_comma_kept_when_merge_exceeds_max_duration():
    result = _merge([_seg(0.0, 6.0, " אמר רבא,"), _seg(6.1, 10.5, " מאי טעמא,")])
    assert _texts(result) == [" אמר רבא,", " מאי טעמא,"]


def test_merge_up_to_exactly_max_duration_allowed():
    result = _merge([_seg(0.0, 6.0, " אמר רבא,"), _seg(6.1, 10.0, " מאי טעמא,")])
    assert _texts(result) == [" אמר רבא, מאי טעמא,"]


def test_max_duration_measured_from_merged_segment_start():
    result = _merge(
        [_seg(0.0, 4.0, " א,"), _seg(4.1, 8.0, " ב,"), _seg(8.1, 12.0, " ג,"), _seg(12.1, 16.0, " ד,")]
    )
    assert _texts(result) == [" א, ב,", " ג, ד,"]


def test_one_word_segment_after_sentence_end_or_pause_kept():
    result = _merge([_seg(20.0, 25.62, " הן."), _seg(25.62, 26.10, " בכלל,"), _seg(26.5, 27.28, " בכלל.")])
    assert _texts(result) == [" הן.", " בכלל,", " בכלל."]


def test_one_word_segment_at_comma_without_pause_merged():
    result = _merge([_seg(0.0, 2.0, " אמר רבא,"), _seg(2.0, 2.4, " בכלל,")])
    assert _texts(result) == [" אמר רבא, בכלל,"]


def test_crossover_segment_never_merged():
    result = _merge([_seg(0.0, 2.0, " אמר רבא,"), {"start": 2.05}])
    assert result == [_seg(0.0, 2.0, " אמר רבא,"), {"start": 2.05}]


def test_custom_thresholds():
    segments = [_seg(0.0, 2.0, " אמר רבא,"), _seg(2.5, 4.0, " מאי טעמא,")]
    assert len(_merge(segments, pause_threshold=1.0)) == 1
    assert len(_merge(segments, pause_threshold=1.0, max_merged_duration=3.0)) == 2


def test_empty_and_single_segment_slices_unchanged():
    gen = WhisperDatasetGenerator()
    slices = [{"seek": 0.0, "segments": []}, {"seek": 30.0, "segments": [_seg(0.0, 2.0, " אמר רבא,")]}]
    assert gen._merge_slice_segments(slices) == slices
    assert gen._merge_slice_segments([]) == []


def test_input_slices_not_modified():
    segments = [_seg(0.0, 2.0, " אמר רבא,"), _seg(2.1, 4.0, " מאי טעמא.")]
    slices = [{"seek": 0.0, "segments": segments}]
    WhisperDatasetGenerator()._merge_slice_segments(slices)
    assert slices[0]["segments"] == [_seg(0.0, 2.0, " אמר רבא,"), _seg(2.1, 4.0, " מאי טעמא.")]
