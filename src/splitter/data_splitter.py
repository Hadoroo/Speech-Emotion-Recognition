from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_ROOT = PROJECT_ROOT / "dataset" / "processed"
SPLIT_ROOT = PROJECT_ROOT / "dataset" / "splits"

DATASETS = ("CREMAD", "RAVDESS")
TEST_SIZE = 0.30
EVAL_SIZE = 0.20  # 20% dari training pool (70% data awal)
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
    """Split awal: training pool dan test, dengan stratifikasi emosi."""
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
    subset_idx: np.ndarray,
    pool_idx: np.ndarray,
    target_fraction: float,
) -> float:
    """
    Skor split subset terhadap pool asal.
    Nilai lebih rendah berarti ukuran dan distribusi kelas lebih mendekati target.
    """
    pool_size = len(pool_idx)
    subset_size = len(subset_idx)
    size_error = abs(subset_size / max(pool_size, 1) - target_fraction)

    pool_counts = Counter(records[i]["emotion"] for i in pool_idx)
    subset_counts = Counter(records[i]["emotion"] for i in subset_idx)

    class_errors = []
    for label, pool_count in pool_counts.items():
        pool_fraction = pool_count / max(pool_size, 1)
        subset_fraction = subset_counts[label] / max(subset_size, 1)
        class_errors.append(abs(subset_fraction - pool_fraction))

    return 2.0 * size_error + float(np.mean(class_errors))



def speaker_independent_split(
    records: list[dict],
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    candidates: int = GROUP_CANDIDATES,
) -> tuple[list[int], list[int]]:
    """
    Split awal berdasarkan speaker. Logika ini dipertahankan dari splitter lama
    agar test split tetap sama untuk inventory dan seed yang sama.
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

        if set(labels[train_idx]) != set(labels) or set(labels[test_idx]) != set(labels):
            continue

        score = _split_score(records, test_idx, indices, test_size)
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


def split_training_pool_random(
    records: list[dict],
    train_pool_idx: list[int],
    eval_size: float = EVAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[list[int], list[int]]:
    """Bagi training pool menjadi train dan eval dengan stratifikasi emosi."""
    pool_idx = np.asarray(train_pool_idx, dtype=np.int64)
    labels = np.array([records[i]["emotion"] for i in pool_idx])

    if len(set(labels)) < 2 or min(Counter(labels).values()) < 2:
        raise ValueError(
            "Pembagian train/eval stratified membutuhkan minimal dua sampel "
            "untuk setiap kelas di training pool."
        )

    train_idx, eval_idx = train_test_split(
        pool_idx,
        test_size=eval_size,
        random_state=random_state,
        stratify=labels,
    )
    return sorted(train_idx.tolist()), sorted(eval_idx.tolist())


def split_training_pool_speaker_independent(
    records: list[dict],
    train_pool_idx: list[int],
    eval_size: float = EVAL_SIZE,
    random_state: int = RANDOM_STATE + 1,
    candidates: int = GROUP_CANDIDATES,
) -> tuple[list[int], list[int]]:
    """
    Bagi training pool berdasarkan speaker.
    Tidak ada speaker yang muncul pada train dan eval.
    """
    pool_idx = np.asarray(train_pool_idx, dtype=np.int64)
    groups = np.array([records[i]["speaker_id"] for i in pool_idx])
    labels = np.array([records[i]["emotion"] for i in pool_idx])
    local_indices = np.arange(len(pool_idx))

    if len(np.unique(groups)) < 2:
        raise ValueError("Train/eval speaker split memerlukan >= 2 speaker.")

    splitter = GroupShuffleSplit(
        n_splits=candidates,
        test_size=eval_size,
        random_state=random_state,
    )

    all_labels = set(labels)
    best = None
    best_score = float("inf")

    for local_train_idx, local_eval_idx in splitter.split(
        local_indices, labels, groups
    ):
        train_speakers = set(groups[local_train_idx])
        eval_speakers = set(groups[local_eval_idx])

        if train_speakers.intersection(eval_speakers):
            continue

        # Pertahankan semua kelas pada train dan eval jika memungkinkan.
        if set(labels[local_train_idx]) != all_labels:
            continue
        if set(labels[local_eval_idx]) != all_labels:
            continue

        global_train_idx = pool_idx[local_train_idx]
        global_eval_idx = pool_idx[local_eval_idx]

        score = _split_score(
            records,
            global_eval_idx,
            pool_idx,
            eval_size,
        )
        if score < best_score:
            best_score = score
            best = (global_train_idx.copy(), global_eval_idx.copy())

    if best is None:
        raise ValueError(
            "Tidak ditemukan pembagian train/eval speaker-independent yang "
            "memuat semua kelas pada kedua subset. Coba ubah eval-size atau "
            "periksa jumlah speaker per kelas."
        )

    train_idx, eval_idx = best
    return sorted(train_idx.tolist()), sorted(eval_idx.tolist())


def _write_manifest(
    records: list[dict],
    indices: list[int],
    output_path: Path,
    split_name: str,
    strategy: str,
) -> None:
    columns = [
        "dataset",
        "utterance_id",
        "filename",
        "relative_path",
        "speaker_id",
        "emotion",
        "split",
        "strategy",
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for index in indices:
            row = dict(records[index])
            row["split"] = split_name
            row["strategy"] = strategy
            writer.writerow(row)


def write_splits(
    records: list[dict],
    train_full_idx: list[int],
    train_idx: list[int],
    eval_idx: list[int],
    test_idx: list[int],
    output_dir: Path,
    strategy: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_manifest(
        records, train_full_idx, output_dir / "train_full.csv",
        "train_full", strategy
    )
    _write_manifest(
        records, train_idx, output_dir / "train.csv", "train", strategy
    )
    _write_manifest(
        records, eval_idx, output_dir / "eval.csv", "eval", strategy
    )
    _write_manifest(
        records, test_idx, output_dir / "test.csv", "test", strategy
    )

    # all.csv berisi pembagian final yang saling eksklusif.
    all_indices = [
        ("train", train_idx),
        ("eval", eval_idx),
        ("test", test_idx),
    ]
    columns = [
        "dataset",
        "utterance_id",
        "filename",
        "relative_path",
        "speaker_id",
        "emotion",
        "split",
        "strategy",
    ]
    with (output_dir / "all.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for split_name, indices in all_indices:
            for index in indices:
                row = dict(records[index])
                row["split"] = split_name
                row["strategy"] = strategy
                writer.writerow(row)


def _speaker_set(records: list[dict], indices: list[int]) -> set[str]:
    return {records[i]["speaker_id"] for i in indices}


def _print_subset_summary(
    name: str,
    records: list[dict],
    indices: list[int],
    total: int,
) -> None:
    emotion_counts = Counter(records[i]["emotion"] for i in indices)
    speakers = _speaker_set(records, indices)

    print(
        f"{name:10s}: {len(indices):5d} ({len(indices) / total:.2%}) | "
        f"speakers={len(speakers)} | emotions={dict(sorted(emotion_counts.items()))}"
    )


def print_summary(
    records: list[dict],
    train_full_idx: list[int],
    train_idx: list[int],
    eval_idx: list[int],
    test_idx: list[int],
    strategy: str,
) -> None:
    total = len(records)

    print(f"\n[{strategy}]")
    _print_subset_summary("train_full", records, train_full_idx, total)
    _print_subset_summary("train", records, train_idx, total)
    _print_subset_summary("eval", records, eval_idx, total)
    _print_subset_summary("test", records, test_idx, total)

    train_speakers = _speaker_set(records, train_idx)
    eval_speakers = _speaker_set(records, eval_idx)
    test_speakers = _speaker_set(records, test_idx)

    print(
        "Speaker overlap | "
        f"train/eval={len(train_speakers & eval_speakers)} | "
        f"train/test={len(train_speakers & test_speakers)} | "
        f"eval/test={len(eval_speakers & test_speakers)}"
    )


def validate_indices(
    records: list[dict],
    train_full_idx: list[int],
    train_idx: list[int],
    eval_idx: list[int],
    test_idx: list[int],
    strategy: str,
) -> None:
    """Validasi kelengkapan, tidak ada overlap utterance, dan speaker bila perlu."""
    sets = {
        "train_full": set(train_full_idx),
        "train": set(train_idx),
        "eval": set(eval_idx),
        "test": set(test_idx),
    }

    if sets["train"] & sets["eval"]:
        raise RuntimeError("Utterance overlap antara train dan eval.")
    if sets["train"] & sets["test"]:
        raise RuntimeError("Utterance overlap antara train dan test.")
    if sets["eval"] & sets["test"]:
        raise RuntimeError("Utterance overlap antara eval dan test.")
    if sets["train"] | sets["eval"] != sets["train_full"]:
        raise RuntimeError("Train dan eval tidak membentuk train_full secara tepat.")
    if sets["train_full"] & sets["test"]:
        raise RuntimeError("Train_full dan test mengalami overlap.")
    if sets["train_full"] | sets["test"] != set(range(len(records))):
        raise RuntimeError("Pembagian tidak mencakup seluruh inventory.")

    if strategy == "speaker_independent":
        train_speakers = _speaker_set(records, train_idx)
        eval_speakers = _speaker_set(records, eval_idx)
        test_speakers = _speaker_set(records, test_idx)

        if train_speakers & eval_speakers:
            raise RuntimeError("Speaker overlap antara train dan eval.")
        if train_speakers & test_speakers:
            raise RuntimeError("Speaker overlap antara train dan test.")
        if eval_speakers & test_speakers:
            raise RuntimeError("Speaker overlap antara eval dan test.")


def process_dataset(
    dataset: str,
    processed_root: Path = PROCESSED_ROOT,
    split_root: Path = SPLIT_ROOT,
    test_size: float = TEST_SIZE,
    eval_size: float = EVAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> None:
    records = build_inventory(dataset, processed_root)
    print(f"\nDataset: {dataset} | Total utterances: {len(records)}")

    # Tahap 1: split awal 70:30. Bagian test berasal dari prosedur lama.
    random_train_full, random_test = stratified_random_split(
        records,
        test_size=test_size,
        random_state=random_state,
    )
    random_train, random_eval = split_training_pool_random(
        records,
        random_train_full,
        eval_size=eval_size,
        random_state=random_state + 1,
    )

    # Tahap 2: speaker-independent split awal, lalu split ulang training pool
    # berdasarkan speaker. Seed dan prosedur split awal dipertahankan.
    speaker_train_full, speaker_test = speaker_independent_split(
        records,
        test_size=test_size,
        random_state=random_state,
        candidates=GROUP_CANDIDATES,
    )
    speaker_train, speaker_eval = split_training_pool_speaker_independent(
        records,
        speaker_train_full,
        eval_size=eval_size,
        random_state=random_state + 1,
        candidates=GROUP_CANDIDATES,
    )

    strategies = {
        "random": (random_train_full, random_train, random_eval, random_test),
        "speaker_independent": (
            speaker_train_full,
            speaker_train,
            speaker_eval,
            speaker_test,
        ),
    }

    for strategy, (
        train_full_idx, train_idx, eval_idx, test_idx
    ) in strategies.items():
        validate_indices(
            records,
            train_full_idx,
            train_idx,
            eval_idx,
            test_idx,
            strategy,
        )

        output_dir = split_root / dataset / strategy
        write_splits(
            records,
            train_full_idx,
            train_idx,
            eval_idx,
            test_idx,
            output_dir,
            strategy,
        )
        print_summary(
            records,
            train_full_idx,
            train_idx,
            eval_idx,
            test_idx,
            strategy,
        )
        print(f"Saved: {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Membuat split train/eval/test untuk CREMA-D dan RAVDESS. "
            "Test dipertahankan 30%; training pool 70% dibagi menjadi "
            "train 80% dan eval 20%."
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
    parser.add_argument("--eval-size", type=float, default=EVAL_SIZE)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size harus di antara 0 dan 1.")
    if not 0.0 < args.eval_size < 1.0:
        parser.error("--eval-size harus di antara 0 dan 1.")

    datasets = DATASETS if args.dataset == "all" else (args.dataset.upper(),)
    for dataset in datasets:
        process_dataset(
            dataset=dataset,
            processed_root=args.processed_root,
            split_root=args.split_root,
            test_size=args.test_size,
            eval_size=args.eval_size,
            random_state=args.random_state,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
