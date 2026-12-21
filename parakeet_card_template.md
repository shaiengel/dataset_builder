---
# For reference on dataset card metadata, see the spec: https://github.com/huggingface/hub-docs/blob/main/datasetcard.md?plain=1
# Doc / guide: https://huggingface.co/docs/hub/datasets-cards
{{ card_data }}
---

# Dataset Card for {{ pretty_name | default("Dataset Name", true) }}

<!-- Provide a quick summary of the dataset. -->

{{ dataset_summary | default("", true) }}

## Dataset Details

### Dataset Description

{{ dataset_description | default("", true) }}

Audio slices of at most 30 seconds from Daf Yomi (Talmud) lessons with plain-text transcripts, for fine-tuning
NVIDIA Parakeet (NeMo). Unlike the Whisper dataset, transcripts contain no timestamp tokens.

- **License:** {{ license | default("[More Information Needed]", true)}}
- **Curated by:** Shai Engel

### How the slices are built

- Lesson audio is aligned word-by-word with the lesson transcript, then cut into slices of at most 30 seconds.
- Each slice takes as many words as fit, and the cut is made in the middle of the latest silence of at least 1s
  (else at least 0.5s, else the longest silence) that leaves a slice of at least 5s.
- Silences longer than 20s keep 10s on each side of the neighbouring speech slices; the rest becomes text-free
  slices with `is_silence` set to true and an empty `text`.
- Text is Hebrew (plus English letters, digits and basic punctuation) with niqqud and cantillation marks removed.
- Slices are independent samples: neighbouring slices of a lesson may land in different splits.
- The test split only contains lessons whose id is all digits.

## Dataset Structure

### Data Fields

Each example in the dataset contains:

- `audio`: An audio column containing:
  - `bytes`: The audio data encoded in MP3 format
  - `path`: A string identifier derived from the source entry ID
  - Sampling rate: Fixed at 16000 Hz, mono
- `text`: The plain-text transcript of the slice (empty for silence slices)
- `metadata`: A dictionary containing:
  - `seek`: Start time of the slice in the original lesson audio (seconds)
  - `duration`: Slice length in seconds (at most 30)
  - `source`: String identifier for the source of the audio
  - `source_id`: Identifier of the lesson
  - `entry_id`: Unique identifier for the source entry
  - `quality_score`: Median alignment probability of the slice's words (0 for silence slices)
  - `is_silence`: Boolean, true if the slice contains no speech
  - `has_prev`: Boolean, true if the lesson has an earlier slice
  - `prev_transcript`: Text of the previous slice (empty if `has_prev` is false)

### Training with NeMo

Use `speech_to_text_finetune.py` with the HF config (`audio_key: audio.array`, `text_key: text`). Set
`normalize_text: false` to keep punctuation, and keep `max_duration` at 30 or more.
