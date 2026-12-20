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
