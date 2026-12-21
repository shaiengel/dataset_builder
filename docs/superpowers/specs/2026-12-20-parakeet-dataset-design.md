# Parakeet Training Dataset — Design

## Goal

Add a third pipeline that builds a HuggingFace dataset for fine-tuning NVIDIA Parakeet (NeMo TDT/RNNT) from the
same S3 lessons used by the Whisper training pipeline.

Unlike the Whisper dataset, a Parakeet sample has no timestamp tokens, no previous-text prompt and no
cross-over segments: it is a slice of audio of at most 30 seconds and its plain transcript. The 30s limit matches the
chunk length used at inference time.

The dataset is consumed by NeMo's `speech_to_text_finetune.py` with the HF config
(`speech_to_text_hf_finetune.yaml`: `audio_key: audio.array`, `sample_rate_key: audio.sampling_rate`,
`text_key: text`). When training, set `normalize_text: false` to keep punctuation, and keep any `max_duration`
filter at 30 or above.

## Decisions

| Topic | Decision |
|---|---|
| Output format | HuggingFace dataset (Arrow), saved to `output/parakeet_dataset`, uploaded with the existing CLI |
| Max sample length | 30s (configurable) |
| Text | Punctuation kept; English kept; same normalization as Whisper minus the Whisper-only chars `<>\|` (configurable) |
| Cut rule | Among cuts that leave a slice ≥ 5s (all cuts if none does): latest gap ≥ 1.0s, else latest gap ≥ 0.5s, else the longest gap; cut at the middle of the gap |
| Long gaps | Each neighbouring speech slice keeps at most 10s of silence; a remaining middle ≥ 2.0s becomes text-free `is_silence` samples |
| Metadata | Kept (shape of the Whisper metadata) plus `is_silence`; `prev_transcript` / `has_prev` are kept for traceability only — Parakeet does not use previous context |
| Structure | Same layering as the rest of the repo: domain ABC, infrastructure implementations, `LessonProcessor` service, DI container, `Config` |
| Progress | Separate `progress_parakeet.json` / `failed_parakeet.json`, so lessons already processed for Whisper are not skipped |

## Slicing algorithm (`WordSlicer`)

Input: the aligned words of one lesson (`start`, `end`, `word`, `probability`) in time order, and the audio duration.
Output: an ordered list of `Slice(start, end, words, is_silence)`. Slices never overlap.

Parameters (constructor, from `Config` via DI):

| Name | Default | Meaning |
|---|---|---|
| `max_duration` | 30.0 | Longest slice, speech or silence |
| `primary_gap` | 1.0 | Preferred minimum gap to cut at |
| `fallback_gap` | 0.5 | Minimum gap when no primary gap exists |
| `max_edge_silence` | 10.0 | Most silence a speech slice keeps on either side of its words |
| `min_silence_sample` | 2.0 | Shortest leftover silence emitted as an `is_silence` slice; shorter leftovers are dropped |
| `min_slice_duration` | 5.0 | A cut is only a candidate if the slice it ends is at least this long (all cuts are candidates if none is) |

Steps:

1. Keep words in transcript order; clamp each word to `[previous word end, audio_duration]`. Drop (with a warning) any word longer than `max_duration`.
2. **Lesson start.** The first speech slice starts at `max(0, first_word.start - max_edge_silence)`. If that start is
   ≥ `min_silence_sample`, emit `[0, start]` as silence slice(s).
3. **Fill the window.** From `cursor`, take every remaining word whose `end ≤ cursor + max_duration`. If this is all
   the remaining words, go to step 7. If the window is empty (the next word ends after `cursor + max_duration`
   because of leading silence), move `cursor` to `next_word.start` and retry; if it is still empty, the word is
   dropped as in step 1.
4. **Choose the gap** among the gaps after each word in the window — between consecutive window words, plus the gap
   from the last window word to the first word outside it (`gap = next.start - prev.end`): the latest gap ≥
   `primary_gap`; else the latest gap ≥ `fallback_gap`; else the gap with the largest length (latest on ties).
   Only gaps whose cut (step 5) ends the current slice at ≥ `cursor + min_slice_duration` are candidates; if no gap
   qualifies, all gaps are.
   The slice end computed in step 5 is clamped to `cursor + max_duration` (this only matters for the gap after the
   last window word).
5. **Cut.** For the chosen gap `[a, b]`:
   - if `(b - a) / 2 ≤ max_edge_silence`: cut at `(a + b) / 2`; the current slice ends there and the next starts there;
   - otherwise: the current slice ends at `a + max_edge_silence`, the next starts at `b - max_edge_silence`, and the
     middle `[a + max_edge_silence, b - max_edge_silence]` is emitted as silence slice(s) if it is
     ≥ `min_silence_sample`, otherwise dropped.
   - if the end is clamped to `cursor + max_duration` (step 4), the next slice still starts no earlier than
     `b - max_edge_silence`; the silence in between follows the same silence-slice rule.
6. Set `cursor` to the next slice's start and continue at step 3.
7. **Lesson end.** The last speech slice ends at
   `min(last_word.end + max_edge_silence, audio_duration, cursor + max_duration)`. If the
   remaining tail is ≥ `min_silence_sample`, emit it as silence slice(s).

Silence slices longer than `max_duration` are split into equal parts of at most `max_duration`.

Because the window is measured from `cursor` (which may include leading silence), every speech slice is at most
`max_duration` long. With the defaults, gaps up to 20s are cut in the middle; silence slices only come from gaps
longer than 22s (or long lesson heads/tails).

Invariants: slices are ordered and non-overlapping; every slice is ≤ `max_duration`; every kept word belongs to exactly
one speech slice; silence slices contain no words.

## Components

### Domain

- `domain/dataset_generator.py` — `DatasetGenerator` ABC becomes model-agnostic:
  `prepare_training_dataset(segments, audio_file, metadata, copy_metadata_fields) -> Dataset | None`.
  Model-specific parameters move to constructors.
- `domain/slice.py` — `Slice` dataclass (`start`, `end`, `words: list[Word]`, `is_silence`).

### Infrastructure

- `text_normalizer.py` — `TextNormalizer(excluded_chars: str = "")` with `normalize(text) -> str`. The body is today's
  `normalize_asr_text` from `whisper_dataset_generator.py`; characters in `excluded_chars` are removed from the
  whitelist. Whisper uses `""` (unchanged output), Parakeet uses `Config.parakeet_excluded_chars` (`"<>|"`).
  The Parakeet generator strips leading/trailing whitespace of the final text; Whisper's boundary-space behaviour is
  unchanged.
- `word_slicer.py` — `WordSlicer(...)` with `slice(words, audio_duration) -> list[Slice]`. Pure logic, no audio, no I/O.
- `parakeet_dataset_generator.py` — `ParakeetDatasetGenerator(slicer, normalizer)` implements `DatasetGenerator`:
  flattens segments into `Word`s, calls the slicer, reads each slice's audio from the WAV at 16 kHz, encodes it as MP3
  (as the Whisper generator does), and builds a `Dataset` with the schema below. A failing slice is logged and skipped.
- `whisper_dataset_generator.py` — `slice_length` and quality thresholds become constructor parameters (DI); uses
  `TextNormalizer` instead of the module function. Output unchanged. `normalize_asr_text` stays importable from
  `whisper_dataset_generator` (thin wrapper over `TextNormalizer().normalize`) because
  `tests/test_transcript_spacing.py` imports it.
- `dependency_injection.py` — shared providers (config, session, S3, reader, parsers, segment parser, dataset manager)
  stay in `DependenciesContainer`. A `ParakeetContainer` provides the Parakeet `TextNormalizer`, `WordSlicer`,
  `ParakeetDatasetGenerator` and a `LessonProcessor` with `output_path=config.output_parakeet_dataset_path`.

### Services

- `services/processor.py` — `LessonProcessor` receives `output_path` in its constructor and calls the generator with
  the model-agnostic signature. The Whisper container passes `config.output_dataset_path`.

### Entry point

- `parakeet_main.py` — same flow and summary as `main.py` (including `--limit`), using `ParakeetContainer`,
  `progress_parakeet.json` and `failed_parakeet.json`, logging to `parakeet_dataset_builder.log`. The summary adds the
  number and total duration of silence samples.

`CLAUDE.md` is updated with the new pipeline, command, output path and files.

### Config (env-overridable)

| Field | Env var | Default |
|---|---|---|
| `output_parakeet_dataset_path` | `OUTPUT_PARAKEET_DATASET_PATH` | `output/parakeet_dataset` |
| `parakeet_max_duration` | `PARAKEET_MAX_DURATION` | `30.0` |
| `parakeet_primary_gap` | `PARAKEET_PRIMARY_GAP` | `1.0` |
| `parakeet_fallback_gap` | `PARAKEET_FALLBACK_GAP` | `0.5` |
| `parakeet_max_edge_silence` | `PARAKEET_MAX_EDGE_SILENCE` | `10.0` |
| `parakeet_min_silence_sample` | `PARAKEET_MIN_SILENCE_SAMPLE` | `2.0` |
| `parakeet_min_slice_duration` | `PARAKEET_MIN_SLICE_DURATION` | `5.0` |
| `parakeet_excluded_chars` | `PARAKEET_EXCLUDED_CHARS` | `<>\|` |

## Output schema

```
audio: Audio(sampling_rate=16000)
text: string                      # normalized transcript; "" for silence samples
metadata:
  seek: float32                   # slice start in the lesson (s)
  duration: float32               # slice length (s)
  source: string
  source_id: string
  entry_id: string
  quality_score: float32          # median word probability; 0 for silence
  is_silence: bool
  prev_transcript: string         # text of the previous slice in the lesson ("" if none)
  has_prev: bool
```

`prev_transcript` refers to the immediately preceding slice (speech or silence) of the same lesson.

Upload uses the existing CLI, including the group split by `source_id`:

```bash
uv run python -m dataset_builder.infrastructure.hf_dataset_manager \
  --dataset-path output/parakeet_dataset \
  --repo-id portal-daf-yomi/portal-daf-yomi-parakeet-training --test-size 0.1
```

## Error handling

- S3 read failure, MP3→WAV failure, or alignment `NO_DATA`: lesson skipped with `skip_reason`, written to
  `failed_parakeet.json`.
- Alignment `TRUNCATED`: WAV truncated at `truncate_at` before slicing (unchanged behaviour).
- Per-slice audio failure: logged, slice skipped, lesson continues.
- Word longer than `max_duration`: skipped with a warning.

## Testing

- `tests/test_word_slicer.py` (synthetic words, no audio): all words fit → one slice; latest ≥1s gap chosen; fallback
  to ≥0.5s; fallback to the longest gap; middle cut for gaps ≤ 20s; gap > 20s → 10s edges + silence slices ≤ 30s;
  leftover < 2s dropped; long silence at lesson start/end; word > 30s skipped; invariants (ordered, non-overlapping,
  ≤ 30s, each word in exactly one slice).
- `tests/test_text_normalizer.py`: `<>|` excluded vs kept; English and punctuation preserved; Whisper output unchanged.
- `tests/test_parakeet_dataset_generator.py`: small generated WAV → schema, 16 kHz, audio length matches `duration`,
  silence slices have empty text.
- Existing tests (`test_merge_slice_segments`, `test_transcript_spacing`) still pass.

## Out of scope

- NeMo JSONL manifests / WAV export.
- VAD or energy checks to verify that silence slices are really silent (`is_silence` lets you filter or cap them at
  training time).
- Training configuration and scripts.
