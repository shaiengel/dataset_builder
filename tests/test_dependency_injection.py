from dependency_injector import providers

from dataset_builder.infrastructure.dependency_injection import DependenciesContainer, ParakeetContainer
from dataset_builder.infrastructure.parakeet_dataset_generator import ParakeetDatasetGenerator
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


def test_parakeet_container_wires_parakeet_generator():
    container = ParakeetContainer()
    processor = _processor(container)
    config = container.config()
    generator = processor._dataset_generator
    assert processor._output_path == config.output_parakeet_dataset_path
    assert isinstance(generator, ParakeetDatasetGenerator)
    assert generator._slicer._max_duration == config.parakeet_max_duration
    assert generator._slicer._max_edge_silence == config.parakeet_max_edge_silence
    assert generator._slicer._min_slice_duration == config.parakeet_min_slice_duration
    assert generator._normalizer.normalize("a|b") == "ab"


def test_parakeet_container_does_not_change_whisper_container():
    assert isinstance(_processor(DependenciesContainer())._dataset_generator, WhisperDatasetGenerator)
