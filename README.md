# dataset-builder

See `CLAUDE.md` for the dataset pipelines. This file covers uploading the fine-tuned models.

## Model upload

The `model_upload/` folder holds the Hugging Face model cards and the upload script:

| File | Purpose |
|---|---|
| `hf_model_manager.py` | Uploads a model folder and a card to the Hub |
| `model_card.md` | Card for `portal-daf-yomi/whisper-large-v3` |
| `model_card_ct2.md` | Card for `portal-daf-yomi/whisper-large-v3-ct2` (CTranslate2) |
| `model_card_turbo.md` | Card for `portal-daf-yomi/whisper-large-v3-turbo` |
| `model_card_turbo_ct2.md` | Card for `portal-daf-yomi/whisper-large-v3-turbo-ct2` (CTranslate2) |

The script uploads only the inference files (weights, config and tokenizer files, no optimizer state), then pushes the card as `README.md`. It reads `HF_TOKEN` from `.env`. Run the commands from the project root.

```bash
# portal-daf-yomi/whisper-large-v3
uv run python model_upload/hf_model_manager.py --model-path "C:/Users/z0050yye/Downloads/checkpoint-19843-large-cosine-new/checkpoint-6843" --repo-id portal-daf-yomi/whisper-large-v3 --card-path model_card.md

# portal-daf-yomi/whisper-large-v3-ct2
uv run python model_upload/hf_model_manager.py --model-path "C:/portal/model/portal-whisper-large-v3-19843-cosine-ct2-new" --repo-id portal-daf-yomi/whisper-large-v3-ct2 --card-path model_card_ct2.md

# portal-daf-yomi/whisper-large-v3-turbo
uv run python model_upload/hf_model_manager.py --model-path "C:/Users/z0050yye/Downloads/whisper-ivrit-talmud-large-v3-turbo-new/whisper-large-v3-turbo-new" --repo-id portal-daf-yomi/whisper-large-v3-turbo --card-path model_card_turbo.md

# portal-daf-yomi/whisper-large-v3-turbo-ct2
uv run python model_upload/hf_model_manager.py --model-path "C:/portal/model/portal-whisper-turbo-v3-22843-cosine-ct2-new" --repo-id portal-daf-yomi/whisper-large-v3-turbo-ct2 --card-path model_card_turbo_ct2.md
```

Options:
- `--card-only` re-pushes just the card. `--model-path` is still required but is not used.
- `--private` creates the repo as private.
- `--card-path` accepts a path relative to `model_upload/`.

The model tree on the Hub comes from `base_model` in each card's front matter. Each card names only its direct parent, and the Hub follows the chain from there.
