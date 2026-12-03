---
license: cc-by-4.0
language:
- he
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: ivrit-ai/whisper-large-v3-turbo
base_model_relation: finetune
datasets:
- portal-daf-yomi/portal-daf-yomi-whisper-talmud-dataset
tags:
- whisper
- hebrew
- talmud
- daf-yomi
- safetensors
---

# Model Card for portal-daf-yomi/whisper-large-v3-turbo

A Hebrew ASR model specialized for Talmud (Gemara / Daf Yomi) lessons. It is [ivrit-ai/whisper-large-v3-turbo](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo) fine-tuned further on transcribed Daf Yomi lessons, which mix Hebrew with Aramaic and traditional Talmudic terminology. It is the faster, smaller counterpart of [portal-daf-yomi/whisper-large-v3](https://huggingface.co/portal-daf-yomi/whisper-large-v3).

## Model Details

- **Language:** Hebrew (with Aramaic quotations from the Talmud)
- **License:** CC-BY-4.0
- **Model lineage:** [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) → [ivrit-ai/whisper-large-v3-turbo](https://huggingface.co/ivrit-ai/whisper-large-v3-turbo) (Hebrew fine-tune) → **portal-daf-yomi/whisper-large-v3-turbo** (this model, Talmud fine-tune)
- **Architecture:** Whisper large-v3-turbo (32 encoder / 4 decoder layers, 128 mel bins)

## Bias, Risks, and Limitations

- Inherited from the ivrit-ai model: language detection is degraded and translation is not supported. Always set the language to Hebrew explicitly and use the `transcribe` task.
- Transcripts follow the conventions of the training data for spelling, punctuation and Aramaic phrases. They are not a substitute for a vocalized or proofread text.

## How to Get Started

```python
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

model_id = "portal-daf-yomi/whisper-large-v3-turbo"

processor = WhisperProcessor.from_pretrained(model_id)
model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")

# audio: 16 kHz mono float array, up to 10 seconds
inputs = processor(audio, sampling_rate=16000, return_tensors="pt").to("cuda", torch.float16)
ids = model.generate(**inputs, language="hebrew", task="transcribe", return_timestamps=True)
print(processor.batch_decode(ids, skip_special_tokens=True)[0])
```

Or with the pipeline API for long-form audio, using 10-second chunks:

```python
import torch
from transformers import pipeline

asr = pipeline(
    "automatic-speech-recognition",
    model="portal-daf-yomi/whisper-large-v3-turbo",
    torch_dtype=torch.float16,
    device="cuda:0",
)
result = asr(
    "lesson.mp3",
    chunk_length_s=10,
    return_timestamps=True,
    generate_kwargs={"language": "hebrew", "task": "transcribe"},
)
print(result["text"])
```

**Use 10-second chunks.** Talmud lessons are dense speech: about 2.8 tokens per Hebrew word, so a 30-second window can need around 220 tokens. Whisper limits the output of each window to 224 tokens, so dense windows get cut off and text is lost. 10-second chunks stay well under that limit.

**Always set `return_timestamps=True`.** The model was trained only with Whisper-style timestamp tokens (`<|0.00|>`) and never saw `<|notimestamps|>`, so decoding without timestamps is out of distribution. The returned `text` does not include the timestamp tokens, and the segment times are in `result["chunks"]`.

## Training Details

### Training Data

[portal-daf-yomi/portal-daf-yomi-whisper-talmud-dataset](https://huggingface.co/datasets/portal-daf-yomi/portal-daf-yomi-whisper-talmud-dataset): 30-second audio slices cut from Daf Yomi lessons, aligned to transcripts with Whisper-style timestamp tokens, and optionally the previous slice's text as a prompt. Train/test splits are made by whole lesson, so no lesson appears on both sides.

### Training Procedure

The model was fine-tuned from `ivrit-ai/whisper-large-v3-turbo` in two stages, with model selection based on `eval/loss`.

1. **Stage 1: constant learning rate.** Constant learning rate of 1e-5 with 500 warmup steps, planned for 3 epochs. Training was stopped after 2.3 epochs (16,000 steps) based on `eval/loss`, and that checkpoint was taken forward.
2. **Stage 2: cosine decay.** One more epoch (6,843 steps) starting from the stage 1 checkpoint, with a learning rate of 5e-6 and 100 warmup steps, decaying with a cosine schedule to ~0.

Total: about 3.3 epochs (2.3 in stage 1 plus 1 in stage 2).

#### Hyperparameters

| | Stage 1 | Stage 2 |
|---|---|---|
| Learning rate | 1e-5 | 5e-6 |
| Scheduler | `constant_with_warmup` | `cosine` |
| Warmup steps | 500 | 100 |
| Epochs / steps | stopped after 2.3 epochs (of 3 planned) | 1 epoch (6,843 steps) |
| Per-device batch size | 16 | 16 |
| Gradient accumulation | 1 | 1 |
| Weight decay | 0.05 | 0.05 |
| Precision | bf16 mixed precision | bf16 mixed precision |
| Eval / save every | 1,000 steps | 1,000 steps |

#### Preprocessing

Audio is converted to 128-bin log-mel features (Whisper large-v3-turbo), and targets are tokenized with the Whisper tokenizer. The preprocessing follows the [ivrit-ai/asr-training](https://github.com/ivrit-ai/asr-training) recipe, with these settings:

- **Timestamps in every sample:** timestamp tokens were kept in 100% of samples (`--include_timestamps_prob 1.0`), and none were stripped or synthetically injected.
- **Previous text:** the previous slice's transcript was used as a prompt whenever available, which is about 98% of samples.
- **No `<|notimestamps|>` token:** the training data never contains it, so the model always expects to emit timestamps. It is intended for transcribing full lessons with timestamps. If you need output without timestamps, strip the timestamp tokens from the decoded text instead of relying on `<|notimestamps|>`.

## Evaluation

A WER benchmark on full-length lessons is available as [portal-daf-yomi/portal-daf-yomi-evaluation](https://huggingface.co/datasets/portal-daf-yomi/portal-daf-yomi-evaluation).

## Credits

Dataset creation, training and model release by [Shai Engel (shaiengel)](https://huggingface.co/shaiengel).

Built on OpenAI's Whisper and the [ivrit-ai](https://huggingface.co/ivrit-ai) Hebrew fine-tune of it. Note that the base models are released under Apache-2.0; their license notices apply to the derived weights.
