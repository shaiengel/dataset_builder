from dataclasses import dataclass, field
import os

from dotenv import load_dotenv

load_dotenv()
load_dotenv(".env.secret")

# torchcodec (used by datasets' Audio feature) loads FFmpeg's shared DLLs at runtime.
# On Windows, Python does not search PATH for them, so register the folder explicitly.
if os.name == "nt" and (ffmpeg_dll_dir := os.getenv("FFMPEG_DLL_DIR")):
    os.add_dll_directory(ffmpeg_dll_dir)


@dataclass
class Config:
    transcription_bucket: str = field(default_factory=lambda: os.getenv("TRANSCRIPTION_BUCKET", "final-transcription"))
    audio_bucket: str = field(default_factory=lambda: os.getenv("AUDIO_BUCKET", "portal-daf-yomi-audio"))
    aws_region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    aws_profile: str = field(default_factory=lambda: os.getenv("AWS_PROFILE", "portal"))
    output_dataset_path: str = field(default_factory=lambda: os.getenv("OUTPUT_DATASET_PATH", "output/dataset"))
    output_evaluation_path: str = field(default_factory=lambda: os.getenv("OUTPUT_EVALUATION_PATH", "output/evaluation"))
    output_parakeet_dataset_path: str = field(default_factory=lambda: os.getenv("OUTPUT_PARAKEET_DATASET_PATH", "output/parakeet_dataset"))
    parakeet_max_duration: float = field(default_factory=lambda: float(os.getenv("PARAKEET_MAX_DURATION", "30.0")))
    parakeet_primary_gap: float = field(default_factory=lambda: float(os.getenv("PARAKEET_PRIMARY_GAP", "1.0")))
    parakeet_fallback_gap: float = field(default_factory=lambda: float(os.getenv("PARAKEET_FALLBACK_GAP", "0.5")))
    parakeet_max_edge_silence: float = field(default_factory=lambda: float(os.getenv("PARAKEET_MAX_EDGE_SILENCE", "10.0")))
    parakeet_min_silence_sample: float = field(default_factory=lambda: float(os.getenv("PARAKEET_MIN_SILENCE_SAMPLE", "2.0")))
    parakeet_min_slice_duration: float = field(default_factory=lambda: float(os.getenv("PARAKEET_MIN_SLICE_DURATION", "5.0")))
    parakeet_excluded_chars: str = field(default_factory=lambda: os.getenv("PARAKEET_EXCLUDED_CHARS", "<>|"))
    card_language: str = field(default_factory=lambda: os.getenv("CARD_LANGUAGE", "he"))
    card_license: str = field(default_factory=lambda: os.getenv("CARD_LICENSE", "cc-by-4.0"))
    card_description: str = field(default_factory=lambda: os.getenv("CARD_DESCRIPTION", ""))
    card_pretty_name: str = field(default_factory=lambda: os.getenv("CARD_PRETTY_NAME", ""))
    card_template_path: str | None = field(default_factory=lambda: os.getenv("CARD_TEMPLATE_PATH"))
    max_shard_size: str = field(default_factory=lambda: os.getenv("MAX_SHARD_SIZE", "500MB"))
    test_size: float = field(default_factory=lambda: float(os.getenv("TEST_SIZE", "0.1")))
    hf_token: str | None = field(default_factory=lambda: os.getenv("HF_TOKEN"))
