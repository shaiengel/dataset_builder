# Segment merge: split at sentence ends or pauses, not only at pauses

## Why

The fine-tuned model (`whisper-ivrit-talmud-large-v3-turbo`) writes a segment boundary only where the speaker pauses for about 0.3s or more. In continuous speech it writes about one boundary per 30s window, sometimes none. A window with no boundary reaches CTranslate2's 224-token output cap with no timestamp to restart from, and faster-whisper skips the rest of the window. That is the text lost in `33626.mp3`.

The model learned this from the training labels. `_merge_slice_segments` merged two neighbouring segments whenever the gap between them was under 0.3s, so no label had a boundary without a pause, and 21% to 59% of the real sentence ends were removed.

Full background: `C:\portal\training\docs\faster_whisper_missing_text_investigation.md` and `C:\portal\training\docs\create_dataset_segment_merge_change.md`.

## What is a boundary

A boundary is the point where one segment ends and the next one starts. In the label it is two timestamp tokens in a row:

```
<|0.00|> first sentence.<|4.20|><|4.30|> second sentence.<|9.00|>
                         └── one boundary ──┘
```

Each boundary adds 2 tokens to the target. The text tokens do not change.

## The rule

`WhisperDatasetGenerator._merge_slice_segments(slices, pause_threshold=0.3, max_merged_duration=10.0)` walks each slice's segments in order and decides for each one whether to merge it into the previous one:

1. **Sentence end:** if the previous segment ends with `.` `?` or `!`, keep the boundary, whatever the gap.
2. **Pause:** if the gap is at least `pause_threshold` (0.3s), keep the boundary, whatever the punctuation.
3. **Otherwise** (comma or no punctuation, no pause): merge, but only if the merged segment is at most `max_merged_duration` (10s). If it would be longer, keep the boundary.

| previous segment ends with | gap < 0.3s | gap ≥ 0.3s |
|---|---|---|
| `.` `?` `!` | keep (old code merged these) | keep |
| `,` or nothing | merge if result ≤ 10s | keep |

The old rule merged the whole left column. The change keeps the top-left cell: sentence ends in continuous speech.

Details:

- The sentence-end check strips trailing whitespace and the closing characters `"` `'` `”` `’` `״` `)` first, because the text is still raw here (`normalize_asr_text` runs later).
- The gap is rounded to milliseconds before the comparison. Without that, `2.3 - 2.0` is `0.2999…` and a real 0.3s pause would be merged.
- The crossover segment (only `start`, continues in the next slice) is never merged, as before.
- `word_scores` are concatenated on merge, as before.
- Merging happens after slicing and never changes the end of the last complete segment, so slice start times do not change.
- The parameters are method defaults only. They are not in `Config`, and `prepare_training_dataset` calls the merge with the defaults.

## Why each rule is needed

| rule | handles | without it |
|---|---|---|
| sentence end | fast, continuous speech | the original bug: boundaries only at pauses |
| 0.3s pause | slow speech that pauses at commas | slow lessons get fewer boundaries than with the old code |
| 10s limit | long stretches with no punctuation and no pauses | one huge segment (534.6s in lesson 109717), the original problem again |

The pause rule only keeps boundaries, it never merges. Removing it gives fewer boundaries. Boundaries per 30s, from the change document:

| lesson | old (gap < 0.3s) | sentence end + 10s, no pause rule | sentence end + pause + 10s (this change) |
|---|---|---|---|
| 102904 | 6.1 | 7.8 | 10.8 |
| 152156 | 5.3 | 5.0 | 6.7 |
| 109717 | 7.4 | 5.7 | 8.7 |
| 185650 | 4.0 | 5.4 | 6.9 |

## Examples (English for readability)

Sentence end, no pause: kept by rule 1.

```
[0.0–2.0] "So the question is clear."  gap 0.05s  [2.05–4.0] "Now look at the answer,"
→ 2 segments (the old code merged them)
```

Comma with a pause: kept by rule 2.

```
[0.0–3.0] "If he slaughtered it outside,"  gap 0.6s  [3.6–6.0] "then it is forbidden,"
→ 2 segments
```

Comma, no pause, result short: merged by rule 3.

```
[0.0–2.0] "Rava said,"  gap 0.1s  [2.1–4.0] "what is the reason."
→ 1 segment: "Rava said, what is the reason."
```

Comma, no pause, result too long: kept by rule 3.

```
[0.0–6.0] "...,"  gap 0.1s  [6.1–10.5] "...,"
→ 2 segments (merged would be 10.5s)
```

No punctuation and no pauses at all: segments grow to about 10s and then split, so a window still gets at least about 3 boundaries. 10s of dense Hebrew is about 75 tokens, well under the 224 cap.

One-word segments survive only after a sentence end or a pause (`...הן.<|25.62|><|26.14|> בכלל.`). A one-word fragment after a comma with no pause is merged.

## Tests

`tests/test_merge_slice_segments.py` covers:

- boundary after `.` `?` `!` kept with a 0s gap, also with a closing quote or bracket
- boundary after a comma kept at a 0.3s pause
- merge across a comma or no punctuation without a pause
- boundary kept when the merge would exceed 10s; a merge of exactly 10s allowed
- the 10s limit measured from the start of the merged segment
- one-word segments kept after a sentence end or pause, merged after a comma with no pause
- `word_scores` concatenated
- crossover segment never merged
- custom thresholds, empty and single-segment slices, input not modified

```bash
uv run pytest tests
```

## Results on 40 lessons (2026-11-26)

A dataset was built from 40 lessons with the new code (`main.py --limit 40`). All 40 lessons are also in the old `output/dataset_split/train`, so the same lessons can be compared directly. Both have 2,537 samples, so slice starts did not change. Token counts use the `ivrit-ai/whisper-large-v3-turbo` tokenizer (text tokens + timestamps + end-of-text).

| measure | old, same 40 lessons | new | expected |
|---|---|---|---|
| boundaries per sample | 6.18 | 7.94 | more in every lesson: yes, all 40 went up (e.g. 102904: 5.42 → 9.90, 105968: 1.37 → 5.07) |
| gaps under 0.3s | 0.0% | 21.0% (16.1% ≤ 0.2s) | 14% to 43% |
| boundaries with gap < 0.3s after a sentence end | 0 | 3,983 | |
| segment duration | median 2.52s, 2.37% over 10s, max 29.5s | median 2.08s, 0.04% over 10s, max 24.1s | |
| longest text run without a timestamp | median 45, p99 170, 0.67% ≥ 200 tokens | median 35, p99 83, 0% ≥ 200 | should not grow |
| target tokens | mean 180, 9.3% over 224 | mean 183, 11.7% over 224 | may rise slightly |
| samples ending in a crossover | 76.6% | 76.6% | unchanged |
| malformed transcripts | 0 | 0 | |
| rule violations | | 0 | |

A rule violation is a boundary with a gap under 0.3s, no sentence end before it, and a merged length within 10s. There are none. The segments over 10s that remain are original VTT cues: the merge never creates one and never splits one.

More boundaries means shorter segments with fewer tokens each. The window total grows by about 2 tokens per added boundary (mean 180 → 183). More windows will reach the 224 cap, but a cut window that has a recent boundary restarts there and loses nothing.

## Next steps

Before the full build:

1. Move `progress.json` and `failed.json` aside. `main.py` skips every lesson listed there.
2. Set `OUTPUT_DATASET_PATH` to a new folder to keep the old dataset for comparison.
3. Rebuild `dataset_processed_large_turbo` with the training repo's preparator from the new output.
4. `C:\portal\training\create_dataset.py` still has the old 0.3s rule. Make sure no step of the training pipeline uses it.

Training: same base model and hyperparameters as `whisper-ivrit-talmud-large-v3-turbo`, so any difference comes from the labels.

After training:

1. `run_whisper.py --log-windows` on `33626.mp3`: several boundaries per window and no `collapsed` windows at 224 tokens (today 6).
2. WER on the portal eval set with the same engine settings, against 0.0798.

A cheaper first check: train on a few hundred lessons and run only the `33626.mp3` check.

## Open risk

The 0.3s merge comes from ivrit.ai's `create_dataset.py` (upstream commit `c3f47d0`). The post that might explain it was not found, so it is not known whether it had a reason that this change breaks. The eval run after training is what would show it.
