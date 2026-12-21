import argparse
import logging
import sys
from pathlib import Path

from dataset_builder.infrastructure.dependency_injection import ParakeetContainer
from dataset_builder.services.progress_tracker import filter_new_ids, save_failed_ids, save_progress

PROGRESS_FILE = Path("progress_parakeet.json")
FAILED_FILE = Path("failed_parakeet.json")

sys.stderr.reconfigure(encoding="utf-8")

_log_format = "%(asctime)s %(levelname)s %(message)s"
logging.basicConfig(level=logging.INFO, format=_log_format)
_file_handler = logging.FileHandler("parakeet_dataset_builder.log", encoding="utf-8")
_file_handler.setFormatter(logging.Formatter(_log_format))
logging.getLogger().addHandler(_file_handler)


def _format_duration(total_seconds: float) -> str:
    hours, remainder = divmod(int(total_seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def main():
    parser = argparse.ArgumentParser(description="Build Parakeet training dataset from S3 lessons")
    parser.add_argument("--limit", type=int, default=None, help="Max number of new IDs to process per batch")
    args = parser.parse_args()

    container = ParakeetContainer()
    reader = container.reader()
    ids = reader.list_ids()
    ids = filter_new_ids(ids, PROGRESS_FILE, FAILED_FILE)

    if args.limit is not None:
        ids = ids[:args.limit]

    processor = container.processor()
    results = processor.process(ids)

    total_samples = 0
    total_duration = 0.0
    silence_samples = 0
    silence_duration = 0.0
    total_files = 0
    issues = []

    for lesson in results:
        if lesson.skip_reason:
            issues.append((lesson.id, lesson.skip_reason))
            continue
        if lesson.segment_result and lesson.segment_result.mismatch_info:
            issues.append((lesson.id, lesson.segment_result.mismatch_info))
        if lesson.dataset:
            total_files += 1
            for meta in lesson.dataset["metadata"]:
                total_samples += 1
                total_duration += meta["duration"]
                if meta["is_silence"]:
                    silence_samples += 1
                    silence_duration += meta["duration"]

    print(f"\n=== Parakeet Dataset Summary ===")
    print(f"  files    : {total_files}")
    print(f"  samples  : {total_samples}")
    print(f"  duration : {_format_duration(total_duration)}")
    print(f"  silence  : {silence_samples} samples, {_format_duration(silence_duration)}")
    if issues:
        print(f"  issues ({len(issues)}):")
        for lesson_id, info in issues:
            print(f"    [{lesson_id}] {info}")
    else:
        print(f"  issues   : none")

    processed_ids = [lesson.id for lesson in results if lesson.segment_result is not None]
    save_progress(processed_ids, int(total_duration), PROGRESS_FILE)

    failed_ids = [lesson.id for lesson in results if lesson.skip_reason]
    if failed_ids:
        save_failed_ids(failed_ids, FAILED_FILE)


if __name__ == "__main__":
    main()
