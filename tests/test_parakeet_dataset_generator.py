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
