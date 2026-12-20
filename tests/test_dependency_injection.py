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
