import argparse
import logging
from pathlib import Path

from huggingface_hub import HfApi

from dataset_builder.config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

config = Config()

# Inference artifacts only (transformers and CTranslate2 layouts); skips optimizer.pt, scheduler.pt, rng_state.pth, training_args.bin, trainer_state.json.
MODEL_FILE_PATTERNS = [
    "*.safetensors",
    "model.safetensors.index.json",
    "model.bin",
    "vocabulary.json",
    "normalizer.json",
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "special_tokens_map.json",
]


class HuggingFaceModelManager:

    def __init__(self, token: str | None = None) -> None:
        self._api = HfApi(token=token)

    def upload_model(self, model_path: str, repo_id: str, private: bool = False, revision: str | None = None) -> None:
        if not Path(model_path).is_dir():
            raise FileNotFoundError(f"Model directory not found: {model_path}")
        logger.info("Creating model repo %s (private=%s)", repo_id, private)
        self._api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
        logger.info("Uploading model files from %s to %s", model_path, repo_id)
        self._api.upload_folder(
            folder_path=model_path,
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=MODEL_FILE_PATTERNS,
            revision=revision,
            commit_message="Upload model weights",
        )
        logger.info("Model upload complete")

    def upload_model_card(self, card_path: str, repo_id: str) -> None:
        logger.info("Uploading model card %s to %s", card_path, repo_id)
        self._api.upload_file(
            path_or_fileobj=card_path,
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model",
            commit_message="Add model card",
        )
        logger.info("Model card upload complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload a fine-tuned Whisper model and its card to HuggingFace Hub")
    parser.add_argument("--model-path", required=True, help="Local checkpoint directory containing the model files")
    parser.add_argument("--repo-id", default="portal-daf-yomi/whisper-large-v3", help="HuggingFace Hub repo ID (org/model-name)")
    parser.add_argument("--card-path", default="model_card.md", help="Model card markdown, uploaded as README.md (relative paths also resolve inside this folder)")
    parser.add_argument("--private", action="store_true", help="Create the repo as private")
    parser.add_argument("--card-only", action="store_true", help="Upload only the model card, skipping the weights")
    args = parser.parse_args()

    card_path = Path(args.card_path)
    if not card_path.exists():
        card_path = Path(__file__).parent / card_path

    manager = HuggingFaceModelManager(token=config.hf_token)
    if not args.card_only:
        manager.upload_model(args.model_path, args.repo_id, private=args.private)
    manager.upload_model_card(str(card_path), args.repo_id)
