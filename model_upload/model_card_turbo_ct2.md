---
license: cc-by-4.0
language:
- he
library_name: ctranslate2
pipeline_tag: automatic-speech-recognition
base_model: portal-daf-yomi/whisper-large-v3-turbo
base_model_relation: quantized
datasets:
- portal-daf-yomi/portal-daf-yomi-whisper-talmud-dataset
tags:
- whisper
- faster-whisper
- ctranslate2
- hebrew
- talmud
- daf-yomi
---

# Model Card for portal-daf-yomi/whisper-large-v3-turbo-ct2

This is the [CTranslate2](https://github.com/OpenNMT/CTranslate2) (Faster Whisper) weight format of [portal-daf-yomi/whisper-large-v3-turbo](https://huggingface.co/portal-daf-yomi/whisper-large-v3-turbo), a Hebrew ASR model specialized for Talmud (Gemara / Daf Yomi) lessons. See that model's card for training details.

## Model Details

- **Language:** Hebrew (with Aramaic quotations from the Talmud)
- **License:** CC-BY-4.0
- **Model lineage:** [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) → [ivrit-ai/whisper-large-v3-turbo](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo) (Hebrew fine-tune) → [portal-daf-yomi/whisper-large-v3-turbo](https://huggingface.co/portal-daf-yomi/whisper-large-v3-turbo) (Talmud fine-tune) → **portal-daf-yomi/whisper-large-v3-turbo-ct2** (this model, CTranslate2 conversion)
- **Format:** CTranslate2, float16 weights (`model.bin`, about 1.6 GB)

## How to Get Started

Use this model with [faster-whisper](https://github.com/SYSTRAN/faster-whisper/tree/master?tab=readme-ov-file#usage). See its usage section for installation and the full list of options.

```python
from faster_whisper import WhisperModel

model = WhisperModel("portal-daf-yomi/whisper-large-v3-turbo-ct2", device="cuda", compute_type="float16")

segments, info = model.transcribe(
    "lesson.mp3",
    language="he",
    beam_size=5,
)
for segment in segments:
    print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")
```

### Recommended settings

- **`compression_ratio_threshold=2.6` to `2.8`.** The faster-whisper default is 2.4, which was tuned for English. Normal Hebrew text often goes above it, and faster-whisper then treats the window as a failed decode and retries it at random temperatures, keeping a random sample. This makes the output worse and the run slower. Pass it to `model.transcribe(...)`.
- **`word_timestamps=True`.** Recommended, see the first limitation below.
- **`language="he"`.** Always set the language explicitly. Language detection is degraded in this model family.
- **Keep timestamps on.** The model was trained only with timestamp tokens and never saw `<|notimestamps|>`, so do not set `without_timestamps=True`.

## Bias, Risks, and Limitations

- **Truncated last words in a window (rare).** faster-whisper decodes audio in 30-second windows, and Whisper limits the output of each window to 224 tokens. Talmud lessons are dense speech, about 2.8 tokens per Hebrew word, so a 30-second window can reach that limit and be cut off. When the cut happens without a closing timestamp, faster-whisper has no point to restart from and moves on to the next window, so the last words of the cut window can be lost. In our tests this was rare. Setting `word_timestamps=True` recovers most of these cases.
- Inherited from the ivrit-ai model: language detection is degraded and translation is not supported. Always use the `transcribe` task.
- Transcripts follow the conventions of the training data for spelling, punctuation and Aramaic phrases. They are not a substitute for a vocalized or proofread text.

## Conversion

The model was converted from [portal-daf-yomi/whisper-large-v3-turbo](https://huggingface.co/portal-daf-yomi/whisper-large-v3-turbo) with `ct2-transformers-converter` using `--quantization float16`. To load it with a different precision, change `compute_type` in `WhisperModel`; CTranslate2 converts the weights on load.

## Evaluation

A WER benchmark on full-length lessons is available as [portal-daf-yomi/portal-daf-yomi-evaluation](https://huggingface.co/datasets/portal-daf-yomi/portal-daf-yomi-evaluation).

## Credits

Dataset creation, training, conversion and model release by [Shai Engel (shaiengel)](https://huggingface.co/shaiengel).

Built on OpenAI's Whisper and the [ivrit-ai](https://huggingface.co/ivrit-ai) Hebrew fine-tune of it. Note that the base models are released under Apache-2.0; their license notices apply to the derived weights.
