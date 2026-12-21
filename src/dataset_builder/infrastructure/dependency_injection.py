import boto3
from dependency_injector import containers, providers

from dataset_builder.config import Config
from dataset_builder.infrastructure.json_parser import JsonParser
from dataset_builder.infrastructure.parakeet_dataset_generator import ParakeetDatasetGenerator
from dataset_builder.infrastructure.s3_client import S3Client
from dataset_builder.infrastructure.segment_parser import SegmentParser
from dataset_builder.infrastructure.text_normalizer import TextNormalizer
from dataset_builder.infrastructure.vtt_parser import VttParser
from dataset_builder.infrastructure.word_slicer import WordSlicer
from dataset_builder.infrastructure.whisper_dataset_generator import WhisperDatasetGenerator
from dataset_builder.infrastructure.hf_dataset_manager import HuggingFaceDatasetManager
from dataset_builder.services.processor import LessonProcessor
from dataset_builder.services.reader import DatasetReader


def _create_session(config: Config):
    return boto3.Session(
        profile_name=config.aws_profile,
        region_name=config.aws_region,
    )


class DependenciesContainer(containers.DeclarativeContainer):
    config = providers.Singleton(Config)

    session = providers.Singleton(_create_session, config=config)

    s3_boto_client = providers.Singleton(
        lambda sess: sess.client("s3"),
        sess=session,
    )

    s3_client = providers.Singleton(S3Client, client=s3_boto_client)

    reader = providers.Singleton(
        DatasetReader,
        s3_client=s3_client,
        config=config,
    )

    json_parser = providers.Singleton(JsonParser)

    vtt_parser = providers.Singleton(VttParser)

    segment_parser = providers.Singleton(SegmentParser)

    dataset_generator = providers.Singleton(WhisperDatasetGenerator)

    dataset_manager = providers.Singleton(HuggingFaceDatasetManager)

    processor = providers.Singleton(
        LessonProcessor,
        reader=reader,
        json_parser=json_parser,
        vtt_parser=vtt_parser,
        segment_parser=segment_parser,
        dataset_generator=dataset_generator,
        dataset_manager=dataset_manager,
        config=config,
        output_path=config.provided.output_dataset_path,
    )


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
        min_slice_duration=DependenciesContainer.config.provided.parakeet_min_slice_duration,
    )

    dataset_generator = providers.Singleton(
        ParakeetDatasetGenerator,
        slicer=word_slicer,
        normalizer=text_normalizer,
    )

    # Redeclared: the inherited processor points at the parent's dataset_generator provider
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
