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
