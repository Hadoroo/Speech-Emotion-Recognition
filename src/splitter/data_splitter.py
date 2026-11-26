from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selectmion import GroupShuffleSplit, train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_ROOT = PROJECT_ROOT / "dataset" / "processed"
SPLIT_ROOT = PROJECT_ROOT / "dataset" / "splits"

DATASETS = ("CREMAD", "RAVDESS")
TEST_SIZE = 0.30
RANDOM_STATE = 42
GROUP_CANDIDATES = 2000


def parse_cremad(filename: str) -> tuple[str, str]:
    """
    CREMA-D filename example: 1001_DFA_ANG_XX.wav
    speaker_id = 1001; emotion = ANG.
    """
    parts = Path(filename).stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Format nama file CREMA-D tidak dikenali: {filename}")
    speaker_id = parts[0]
    emotion_code = parts[2].upper()
    emotion_map = {
        "ANG": "anger",
        "DIS": "disgust",
        "FEA": "fear",
        "HAP": "happy",
        "NEU": "neutral",
        "SAD": "sad",
    }
    if emotion_code not in emotion_map:
        raise ValueError(f"Kode emosi CREMA-D tidak dikenali: {emotion_code}")
    return speaker_id, emotion_map[emotion_code]


def parse_ravdess(filename: str) -> tuple[str, str]:
    """
    RAVDESS filename example: 03-01-05-01-02-01-12.wav
    emotion is field 3; actor/speaker is field 7.
    """
    parts = Path(filename).stem.split("-")
    if len(parts) != 7:
        raise ValueError(f"Format nama file RAVDESS tidak dikenali: {filename}")
    emotion_code = parts[2]
    speaker_id = parts[6]
    emotion_map = {
        "01": "neutral",
        "02": "calm",
        "03": "happy",
        "04": "sad",
        "05": "anger",
        "06": "fear",
        "07": "disgust",
        "08": "surprise",
    }
    if emotion_code not in emotion_map:
        raise ValueError(f"Kode emosi RAVDESS tidak dikenali: {emotion_code}")
    return speaker_id, emotion_map[emotion_code]


def build_inventory(dataset: str, processed_root: Path) -> list[dict]:
    dataset_dir = processed_root / dataset
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Folder processed tidak ditemukan: {dataset_dir}")

    audio_files = sorted(p for p in dataset_dir.rglob("*.wav") if p.is_file())
    if not audio_files:
        raise FileNotFoundError(f"Tidak ada file WAV di: {dataset_dir}")

    parser = parse_cremad if dataset == "CREMAD" else parse_ravdess
    records = []
    seen_ids = set()

    for path in audio_files:
        speaker_id, emotion = parser(path.name)
        utterance_id = path.relative_to(dataset_dir).with_suffix("").as_posix()
        if utterance_id in seen_ids:
            raise ValueError(f"Utterance ID duplikat: {utterance_id}")
        seen_ids.add(utterance_id)
        records.append({
            "dataset": dataset,
            "utterance_id": utterance_id,
            "filename": path.name,
            "relative_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "speaker_id": str(speaker_id),
            "emotion": emotion,
        })
    return records


def stratified_random_split(
    records: list[dict],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[list[int], list[int]]:
    labels = np.array([r["emotion"] for r in records])
    indices = np.arange(len(records))
    counts = Counter(labels)
    if min(counts.values()) < 2:
        raise ValueError(
            "Stratified random split membutuhkan minimal dua utterance "
            "untuk setiap kelas."
        )
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    return sorted(train_idx.tolist()), sorted(test_idx.tolist())


def _split_score(
    records: list[dict],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    target_test_size: float,
) -> float:
    """Lower is better: test-size mismatch + class-distribution mismatch."""
    total = len(records)
    test_fraction_error = abs(len(test_idx) / total - target_test_size)

    all_counts = Counter(r["emotion"] for r in records)
    test_counts = Counter(records[i]["emotion"] for i in test_idx)
    class_errors = []
    for label, total_count in all_counts.items():
        overall_fraction = total_count / total
        test_fraction = test_counts[label] / max(len(test_idx), 1)
        class_errors.append(abs(test_fraction - overall_fraction))

    # Keep size important, while also preferring similar class distributions.
    return 2.0 * test_fraction_error + float(np.mean(class_errors))


def speaker_independent_split(
    records: list[dict],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    candidates: int = GROUP_CANDIDATES,
) -> tuple[list[int], list[int]]:
    """
    Group split by speaker. Searches deterministic candidate group splits and
    selects one close to the target utterance ratio and class distribution.
    No speaker can occur in both subsets.
    """
    groups = np.array([r["speaker_id"] for r in records])
    labels = np.array([r["emotion"] for r in records])
    indices = np.arange(len(records))

    unique_speakers = np.unique(groups)
    if len(unique_speakers) < 2:
        raise ValueError("Speaker-independent split memerlukan >= 2 speaker.")

    splitter = GroupShuffleSplit(
        n_splits=candidates,
        test_size=test_size,
        random_state=random_state,
    )

    best = None
    best_score = float("inf")
    for train_idx, test_idx in splitter.split(indices, labels, groups):
        train_speakers = set(groups[train_idx])
        test_speakers = set(groups[test_idx])
        if train_speakers.intersection(test_speakers):
            continue

        # Both subsets should contain all emotion classes when feasible.
        if set(labels[train_idx]) != set(labels) or set(labels[test_idx]) != set(labels):
            continue

        score = _split_score(records, train_idx, test_idx, test_size)
        if score < best_score:
            best_score = score
            best = (train_idx.copy(), test_idx.copy())

    if best is None:
        raise ValueError(
            "Tidak ditemukan speaker split yang memuat semua kelas emosi "
            "pada train dan test. Periksa jumlah speaker per kelas atau "
            "pertimbangkan rasio/strategi split lain."
        )

    train_idx, test_idx = best
    return sorted(train_idx.tolist()), sorted(test_idx.tolist())


def write_split(
    records: list[dict],
    train_idx: list[int],
    test_idx: list[int],
    output_dir: Path,
    strategy: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    columns = [
        "dataset", "utterance_id", "filename", "relative_path",
        "speaker_id", "emotion", "split", "strategy",
    ]

    for split_name, indices in (("train", train_idx), ("test", test_idx)):
        output_path = output_dir / f"{split_name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=columns)
            writer.writeheader()
            for index in indices:
                row = dict(records[index])
                row["split"] = split_name
                row["strategy"] = strategy
                writer.writerow(row)

    # Also save a combined manifest for convenience.
    manifest_path = output_dir / "all.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for split_name, indices in (("train", train_idx), ("test", test_idx)):
            for index in indices:
                row = dict(records[index])
                row["split"] = split_name
                row["strategy"] = strategy
                writer.writerow(row)


def print_summary(
    records: list[dict],
    train_idx: list[int],
    test_idx: list[int],
    strategy: str,
) -> None:
    train_speakers = {records[i]["speaker_id"] for i in train_idx}
    test_speakers = {records[i]["speaker_id"] for i in test_idx}

    print(f"\n[{strategy}]")
    print(
        f"Train: {len(train_idx)} ({len(train_idx)/len(records):.2%}) | "
        f"Test: {len(test_idx)} ({len(test_idx)/len(records):.2%})"
    )
    print("Train emotion:", dict(Counter(records[i]["emotion"] for i in train_idx)))
    print("Test emotion :", dict(Counter(records[i]["emotion"] for i in test_idx)))
    print(f"Train speakers: {len(train_speakers)} | Test speakers: {len(test_speakers)}")
    print(f"Speaker overlap: {len(train_speakers.intersection(test_speakers))}")


def process_dataset(
    dataset: str,
    processed_root: Path = PROCESSED_ROOT,
    split_root: Path = SPLIT_ROOT,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> None:
    records = build_inventory(dataset, processed_root)
    print(f"\nDataset: {dataset} | Total utterances: {len(records)}")

    strategies = {
        "random": stratified_random_split(
            records, test_size=test_size, random_state=random_state
        ),
        "speaker_independent": speaker_independent_split(
            records, test_size=test_size, random_state=random_state
        ),
    }

    for strategy, (train_idx, test_idx) in strategies.items():
        output_dir = split_root / dataset / strategy
        write_split(records, train_idx, test_idx, output_dir, strategy)
        print_summary(records, train_idx, test_idx, strategy)
        print(f"Saved: {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Membuat random-stratified dan speaker-independent 70:30 splits "
            "untuk CREMA-D dan RAVDESS."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=("cremad", "ravdess", "all"),
        default="all",
    )
    parser.add_argument("--processed-root", type=Path, default=PROCESSED_ROOT)
    parser.add_argument("--split-root", type=Path, default=SPLIT_ROOT)
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size harus di antara 0 dan 1.")

    datasets = DATASETS if args.dataset == "all" else (args.dataset.upper(),)
    for dataset in datasets:
        process_dataset(
            dataset,
            args.processed_root,
            args.split_root,
            args.test_size,
            args.random_state,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
