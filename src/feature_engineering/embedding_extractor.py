"""
Extract CNN embeddings for SER baseline experiments.

Single feature:
  MFCC-only or MFMC-only -> embedding (120,) per utterance.

Dual branch:
  full      -> MFCC (60,), MFMC (60,) per utterance.
  segmented -> MFCC (N, 60), MFMC (N, 60,) per utterance.

The extractor loads the complete trained checkpoint but invokes only the
embedding methods. Classification heads are not used during extraction.

Expected checkpoint layout:
  checkpoints/{DATASET}/{STRATEGY}/mfcc_only.pth
  checkpoints/{DATASET}/{STRATEGY}/mfmc_only.pth
  checkpoints/{DATASET}/{STRATEGY}/dual_branch.pth

Expected feature layout:
  dataset/features/statistic/{full|segmented}/{MFCC|MFMC}/{DATASET}/...

Output:
  dataset/embedding/single/{STRATEGY}/{MFCC|MFMC}/{DATASET}/...
  dataset/embedding/dual/{full|segmented}/{STRATEGY}/{DATASET}/...
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
MODELS_ROOT = SRC_ROOT / "models"

for import_path in (str(SRC_ROOT), str(MODELS_ROOT)):
    if import_path not in sys.path:
        sys.path.insert(0, import_path)

from src.models.single_branch_cnn import SingleBranchCNN
from src.models.dual_branch_cnn import DualBranchCNN


STATISTIC_ROOT = PROJECT_ROOT / "dataset" / "features" / "statistic"
CHECKPOINT_ROOT = PROJECT_ROOT / "checkpoints"
EMBEDDING_ROOT = PROJECT_ROOT / "dataset" / "embedding"
DATASETS = ("CREMAD", "RAVDESS")
STRATEGIES = ("random", "speaker_independent")
INPUT_DIM = 288


def load_feature_file(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as archive:
        if "features" not in archive:
            raise KeyError(f"Array 'features' tidak ditemukan di {path}")
        features = np.asarray(archive["features"], dtype=np.float32)

    if not np.isfinite(features).all():
        raise ValueError(f"Fitur mengandung NaN/Inf: {path}")
    return features


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {checkpoint_path}")

    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "Format checkpoint tidak sesuai. Diharapkan dictionary checkpoint "
            "yang dibuat oleh train_baselines.py versi terbaru."
        )

    required = {"model_state_dict", "scaler", "class_names", "dataset", "strategy", "model_name"}
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(
            f"Checkpoint {checkpoint_path} tidak memiliki metadata: {sorted(missing)}. "
            "Latih ulang menggunakan train_baselines.py versi terbaru."
        )
    return checkpoint


def load_state(model: torch.nn.Module, checkpoint: dict[str, Any], path: Path):
    state_dict = checkpoint["model_state_dict"]
    if not isinstance(state_dict, dict):
        raise ValueError(f"model_state_dict tidak valid: {path}")

    # Support checkpoints saved from DataParallel.
    state_dict = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Bobot checkpoint tidak cocok dengan arsitektur model saat ini: {path}. "
            "Pastikan checkpoint dibuat dari model versi terbaru."
        ) from exc

    model.eval()
    return model


def validate_checkpoint_metadata(checkpoint, dataset, strategy, model_name, path):
    expected = {
        "dataset": dataset,
        "strategy": strategy,
        "model_name": model_name,
    }
    for key, expected_value in expected.items():
        actual = checkpoint.get(key)
        if actual != expected_value:
            raise ValueError(
                f"Metadata checkpoint tidak cocok pada {path}: "
                f"{key}={actual!r}, seharusnya {expected_value!r}"
            )


def validate_scaler(scaler, keys, checkpoint_path):
    if not isinstance(scaler, dict):
        raise ValueError(f"Scaler tidak valid pada checkpoint: {checkpoint_path}")
    missing = set(keys) - set(scaler)
    if missing:
        raise ValueError(
            f"Scaler checkpoint tidak lengkap ({sorted(missing)}): {checkpoint_path}"
        )

    arrays = {}
    for key in keys:
        array = np.asarray(scaler[key], dtype=np.float32)
        if array.shape != (INPUT_DIM,):
            raise ValueError(
                f"Scaler {key} harus berbentuk ({INPUT_DIM},), ditemukan {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"Scaler {key} mengandung NaN/Inf.")
        arrays[key] = array
    return arrays


def normalize(features, mean, std):
    std_safe = np.where(std < 1e-8, 1.0, std)
    result = ((features - mean) / std_safe).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Hasil normalisasi mengandung NaN/Inf.")
    return result


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def extract_single(
    dataset,
    strategy,
    feature_type,
    checkpoint_path,
    statistic_root,
    output_root,
    device,
    batch_size,
):
    source_dir = statistic_root / "full" / feature_type / dataset
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Folder fitur tidak ditemukan: {source_dir}")
    source_files = sorted(source_dir.rglob("*.npz"))
    if not source_files:
        raise FileNotFoundError(f"Tidak ada file NPZ di {source_dir}")

    checkpoint = load_checkpoint(checkpoint_path, device)
    validate_checkpoint_metadata(
        checkpoint, dataset, strategy,
        "mfcc_only" if feature_type == "MFCC" else "mfmc_only",
        checkpoint_path,
    )
    if checkpoint.get("input_dim", INPUT_DIM) != INPUT_DIM:
        raise ValueError(f"input_dim checkpoint tidak sama dengan {INPUT_DIM}")

    scaler = validate_scaler(
        checkpoint["scaler"], ("mean", "std"), checkpoint_path
    )
    num_classes = len(checkpoint["class_names"])
    model = SingleBranchCNN(num_classes=num_classes, input_dim=INPUT_DIM).to(device)
    load_state(model, checkpoint, checkpoint_path)

    mean, std = scaler["mean"], scaler["std"]
    output_dir = output_root / "single" / strategy / feature_type / dataset
    success, failed = 0, 0

    for start in tqdm(
        range(0, len(source_files), batch_size),
        desc=f"Single {feature_type}/{dataset}/{strategy}",
        unit="batch",
    ):
        paths = source_files[start:start + batch_size]
        arrays, valid_paths = [], []

        for path in paths:
            try:
                feature = load_feature_file(path)
                if feature.shape != (INPUT_DIM,):
                    raise ValueError(
                        f"Fitur full harus ({INPUT_DIM},), ditemukan {feature.shape}"
                    )
                arrays.append(normalize(feature, mean, std))
                valid_paths.append(path)
            except Exception as exc:
                print(f"[GAGAL] {path}: {type(exc).__name__}: {exc}")
                failed += 1

        if not arrays:
            continue

        tensor = torch.from_numpy(np.stack(arrays)).to(device)
        with torch.inference_mode():
            embeddings = model.extract_embedding(tensor).cpu().numpy()

        for path, embedding in zip(valid_paths, embeddings):
            relative = path.relative_to(source_dir)
            output_path = (output_dir / relative).with_suffix(".npz")
            try:
                save_npz(
                    output_path,
                    embedding=embedding.astype(np.float32),
                    feature_type=np.asarray(feature_type),
                    dataset=np.asarray(dataset),
                    strategy=np.asarray(strategy),
                    source_file=np.asarray(str(relative)),
                )
                success += 1
            except Exception as exc:
                print(f"[GAGAL SIMPAN] {output_path}: {type(exc).__name__}: {exc}")
                failed += 1

    return success, failed


def pair_feature_files(statistic_root: Path, mode: str, dataset: str):
    mfcc_dir = statistic_root / mode / "MFCC" / dataset
    mfmc_dir = statistic_root / mode / "MFMC" / dataset
    if not mfcc_dir.is_dir():
        raise FileNotFoundError(f"Folder MFCC tidak ditemukan: {mfcc_dir}")
    if not mfmc_dir.is_dir():
        raise FileNotFoundError(f"Folder MFMC tidak ditemukan: {mfmc_dir}")

    mfcc_files = {p.relative_to(mfcc_dir): p for p in mfcc_dir.rglob("*.npz")}
    mfmc_files = {p.relative_to(mfmc_dir): p for p in mfmc_dir.rglob("*.npz")}

    only_mfcc = set(mfcc_files) - set(mfmc_files)
    only_mfmc = set(mfmc_files) - set(mfcc_files)
    if only_mfcc or only_mfmc:
        raise ValueError(
            f"Pasangan fitur {dataset}/{mode} tidak lengkap: "
            f"{len(only_mfcc)} MFMC hilang, {len(only_mfmc)} MFCC hilang."
        )

    return [
        (relative, mfcc_files[relative], mfmc_files[relative])
        for relative in sorted(mfcc_files)
    ]


def extract_dual(
    dataset,
    strategy,
    mode,
    checkpoint_path,
    statistic_root,
    output_root,
    device,
):
    if mode not in ("full", "segmented"):
        raise ValueError("mode harus 'full' atau 'segmented'.")

    pairs = pair_feature_files(statistic_root, mode, dataset)
    if not pairs:
        raise FileNotFoundError(f"Tidak ada pasangan fitur {dataset}/{mode}.")

    checkpoint = load_checkpoint(checkpoint_path, device)
    validate_checkpoint_metadata(
        checkpoint, dataset, strategy, "dual_branch", checkpoint_path
    )
    if checkpoint.get("input_dim", INPUT_DIM) != INPUT_DIM:
        raise ValueError(f"input_dim checkpoint tidak sama dengan {INPUT_DIM}")

    scaler = validate_scaler(
        checkpoint["scaler"],
        ("mfcc_mean", "mfcc_std", "mfmc_mean", "mfmc_std"),
        checkpoint_path,
    )
    num_classes = len(checkpoint["class_names"])
    model = DualBranchCNN(num_classes=num_classes, input_dim=INPUT_DIM).to(device)
    load_state(model, checkpoint, checkpoint_path)

    output_dir = output_root / "dual" / mode / strategy / dataset
    success, failed = 0, 0

    for relative, mfcc_path, mfmc_path in tqdm(
        pairs,
        desc=f"Dual {mode}/{dataset}/{strategy}",
        unit="utterance",
    ):
        try:
            mfcc = load_feature_file(mfcc_path)
            mfmc = load_feature_file(mfmc_path)

            if mode == "full":
                if mfcc.shape != (INPUT_DIM,) or mfmc.shape != (INPUT_DIM,):
                    raise ValueError(
                        "Fitur full harus (288,); "
                        f"MFCC={mfcc.shape}, MFMC={mfmc.shape}"
                    )
            else:
                if (
                    mfcc.ndim != 2 or mfmc.ndim != 2
                    or mfcc.shape[1] != INPUT_DIM
                    or mfmc.shape[1] != INPUT_DIM
                ):
                    raise ValueError(
                        "Fitur segmented harus (N, 288); "
                        f"MFCC={mfcc.shape}, MFMC={mfmc.shape}"
                    )
                if mfcc.shape[0] != mfmc.shape[0]:
                    raise ValueError(
                        f"Jumlah segmen berbeda: MFCC={mfcc.shape[0]}, "
                        f"MFMC={mfmc.shape[0]}"
                    )
                if mfcc.shape[0] == 0:
                    raise ValueError("Fitur segmented tidak memiliki segmen.")

            mfcc = normalize(mfcc, scaler["mfcc_mean"], scaler["mfcc_std"])
            mfmc = normalize(mfmc, scaler["mfmc_mean"], scaler["mfmc_std"])

            # Both full and segmented forms are accepted by extract_embeddings.
            mfcc_tensor = torch.from_numpy(mfcc).unsqueeze(0).to(device)
            mfmc_tensor = torch.from_numpy(mfmc).unsqueeze(0).to(device)

            with torch.inference_mode():
                mfcc_embedding, mfmc_embedding = model.extract_embeddings(
                    mfcc_tensor, mfmc_tensor
                )

            mfcc_embedding = mfcc_embedding.squeeze(0).cpu().numpy()
            mfmc_embedding = mfmc_embedding.squeeze(0).cpu().numpy()

            expected_shape = (60,) if mode == "full" else (mfcc.shape[0], 60)
            if mfcc_embedding.shape != expected_shape or mfmc_embedding.shape != expected_shape:
                raise RuntimeError(
                    f"Output embedding tidak sesuai: "
                    f"MFCC={mfcc_embedding.shape}, MFMC={mfmc_embedding.shape}"
                )

            output_path = (output_dir / relative).with_suffix(".npz")
            save_npz(
                output_path,
                mfcc_embedding=mfcc_embedding.astype(np.float32),
                mfmc_embedding=mfmc_embedding.astype(np.float32),
                dataset=np.asarray(dataset),
                strategy=np.asarray(strategy),
                mode=np.asarray(mode),
                source_file=np.asarray(str(relative)),
            )
            success += 1

        except Exception as exc:
            print(f"[GAGAL] {relative}: {type(exc).__name__}: {exc}")
            failed += 1

    return success, failed


def main():
    parser = argparse.ArgumentParser(
        description="Ekstraksi embedding dari checkpoint CNN SER."
    )
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument(
        "--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES)
    )
    parser.add_argument("--statistic-root", type=Path, default=STATISTIC_ROOT)
    parser.add_argument("--checkpoint-root", type=Path, default=CHECKPOINT_ROOT)
    parser.add_argument("--output-root", type=Path, default=EMBEDDING_ROOT)
    parser.add_argument(
        "--dual-modes", nargs="+", choices=("full", "segmented"),
        default=("full", "segmented"),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size harus >= 1.")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA diminta tetapi tidak tersedia.")

    print(f"Device: {device}")
    print(f"Statistic root: {args.statistic_root}")
    print(f"Checkpoint root: {args.checkpoint_root}")
    print(f"Output root: {args.output_root}")

    total_success, total_failed, missing = 0, 0, []

    for dataset in args.datasets:
        for strategy in args.strategies:
            checkpoint_dir = args.checkpoint_root / dataset / strategy
            print(f"\n{'=' * 72}\nDATASET={dataset} | SPLIT={strategy}")

            for model_name, feature_type in (
                ("mfcc_only", "MFCC"),
                ("mfmc_only", "MFMC"),
            ):
                checkpoint_path = checkpoint_dir / f"{model_name}.pth"
                if not checkpoint_path.is_file():
                    missing.append(checkpoint_path)
                    print(f"[LEWATI] Checkpoint tidak ditemukan: {checkpoint_path}")
                    continue

                success, failed = extract_single(
                    dataset, strategy, feature_type, checkpoint_path,
                    args.statistic_root, args.output_root, device, args.batch_size,
                )
                total_success += success
                total_failed += failed
                print(
                    f"[SINGLE {feature_type}] sukses={success}, gagal={failed}"
                )

            dual_checkpoint = checkpoint_dir / "dual_branch.pth"
            if not dual_checkpoint.is_file():
                missing.append(dual_checkpoint)
                print(f"[LEWATI] Checkpoint tidak ditemukan: {dual_checkpoint}")
                continue

            for mode in args.dual_modes:
                success, failed = extract_dual(
                    dataset, strategy, mode, dual_checkpoint,
                    args.statistic_root, args.output_root, device,
                )
                total_success += success
                total_failed += failed
                print(f"[DUAL {mode}] sukses={success}, gagal={failed}")

    print("\n" + "=" * 72)
    print("RINGKASAN EKSTRAKSI")
    print(f"Berhasil: {total_success}")
    print(f"Gagal: {total_failed}")
    print(f"Checkpoint tidak ditemukan: {len(missing)}")
    for path in missing:
        print(f"  - {path}")


if __name__ == "__main__":
    main()
