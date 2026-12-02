from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import dct
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_ROOT = PROJECT_ROOT / "dataset" / "processed"
FEATURE_ROOT = PROJECT_ROOT / "dataset" / "features" / "acoustic"

DATASETS = ("CREMAD", "RAVDESS")
FRAME_LENGTH_MS = 20.0
FRAME_HOP_MS = 10.0
N_MELS = 24
N_MFCC = 24

# Paper menjelaskan framing, Hamming window, FFT, power spectrum,
# Mel filterbank, log, dan DCT. Pre-emphasis tidak disebutkan,
# sehingga default dibuat 0.0. Nilai 0.97 dapat dipakai untuk eksperimen.
PREEMPHASIS = 0.0
EPSILON = 1e-10


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert (samples, channels) audio to mono by channel averaging."""
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 1:
        return audio

    if audio.ndim != 2:
        raise ValueError(f"Bentuk audio tidak didukung: {audio.shape}")

    if audio.shape[1] == 1:
        return audio[:, 0]

    return np.mean(audio, axis=1, dtype=np.float32)


def pre_emphasis(
    signal: np.ndarray,
    coefficient: float = PREEMPHASIS,
) -> np.ndarray:
    """Apply y[n] = x[n] - coefficient * x[n-1]."""
    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 1:
        raise ValueError("Pre-emphasis mengharapkan sinyal mono (array 1D).")
    if signal.size == 0:
        raise ValueError("Audio kosong.")
    if not 0.0 <= coefficient < 1.0:
        raise ValueError("Koefisien pre-emphasis harus berada pada [0, 1).")

    if coefficient == 0.0:
        return signal.copy()

    emphasized = np.empty_like(signal)
    emphasized[0] = signal[0]
    emphasized[1:] = signal[1:] - coefficient * signal[:-1]
    return emphasized


def frame_signal(
    signal: np.ndarray,
    frame_length: int,
    hop_length: int,
) -> np.ndarray:
    """
    Split signal into complete, non-centered frames.
    Incomplete trailing samples are not padded.
    Returns shape: (n_frames, frame_length).
    """
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("Frame length dan hop length harus positif.")

    if signal.size < frame_length:
        raise ValueError(
            f"Durasi audio terlalu pendek: perlu minimal {frame_length} sampel "
            f"untuk satu frame, tersedia {signal.size}."
        )

    n_frames = 1 + (signal.size - frame_length) // hop_length
    shape = (n_frames, frame_length)
    strides = (signal.strides[0] * hop_length, signal.strides[0])

    frames = np.lib.stride_tricks.as_strided(
        signal,
        shape=shape,
        strides=strides,
        writeable=False,
    )
    return np.array(frames, dtype=np.float32, copy=True)


def hz_to_mel_htk(frequencies: np.ndarray | float) -> np.ndarray:
    frequencies = np.asarray(frequencies, dtype=np.float64)
    return 2595.0 * np.log10(1.0 + frequencies / 700.0)


def mel_to_hz_htk(mels: np.ndarray | float) -> np.ndarray:
    mels = np.asarray(mels, dtype=np.float64)
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int = N_MELS,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> np.ndarray:
    """Create triangular HTK Mel filters for the given sample rate."""
    if sample_rate <= 0:
        raise ValueError("Sample rate harus berupa bilangan positif.")
    if n_fft <= 0:
        raise ValueError("n_fft harus positif.")
    if n_mels <= 0:
        raise ValueError("Jumlah Mel filter harus positif.")

    if f_max is None:
        f_max = sample_rate / 2.0

    if not 0 <= f_min < f_max <= sample_rate / 2.0:
        raise ValueError("Rentang frekuensi Mel tidak valid.")

    mel_min = hz_to_mel_htk(f_min)
    mel_max = hz_to_mel_htk(f_max)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz_htk(mel_points)

    fft_frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    filters = np.zeros((n_mels, len(fft_frequencies)), dtype=np.float64)

    for m in range(1, n_mels + 1):
        left, center, right = hz_points[m - 1:m + 2]
        rising = (fft_frequencies - left) / max(center - left, EPSILON)
        falling = (right - fft_frequencies) / max(right - center, EPSILON)
        filters[m - 1] = np.maximum(0.0, np.minimum(rising, falling))

    empty_filters = np.where(np.sum(filters, axis=1) == 0)[0]
    if empty_filters.size:
        raise RuntimeError(
            "Ada Mel filter yang tidak mencakup bin FFT "
            f"(indeks: {empty_filters.tolist()}). "
            "Periksa sample rate, n_fft, dan jumlah Mel filter."
        )

    return filters.astype(np.float32)


def extract_mfcc_mfmc(
    audio: np.ndarray,
    sample_rate: int,
    n_mels: int = N_MELS,
    n_mfcc: int = N_MFCC,
    preemphasis: float = PREEMPHASIS,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract frame-level MFCC and MFMC for any positive sample rate.

    Frame length and hop are specified in milliseconds and converted
    to samples using the audio's actual sample rate.

    MFCC: log(sum(mel_filter * |FFT|^2)) -> DCT-II.
    MFMC: log(sum(mel_filter * |FFT|)).

    Returns:
        mfcc: (n_frames, n_mfcc)
        mfmc: (n_frames, n_mels)
    """
    if sample_rate <= 0:
        raise ValueError(f"Sample rate tidak valid: {sample_rate}")
    if n_mfcc <= 0 or n_mels <= 0:
        raise ValueError("n_mfcc dan n_mels harus positif.")
    if n_mfcc > n_mels:
        raise ValueError("n_mfcc tidak boleh lebih besar dari n_mels.")

    audio = to_mono(audio)
    if audio.size == 0:
        raise ValueError("Audio kosong.")
    if not np.isfinite(audio).all():
        raise ValueError("Audio mengandung nilai NaN atau infinity.")

    emphasized = pre_emphasis(audio, preemphasis)

    # Millisecond-based framing makes the temporal frame configuration
    # independent of the recording sample rate.
    frame_length = int(round(sample_rate * FRAME_LENGTH_MS / 1000.0))
    hop_length = int(round(sample_rate * FRAME_HOP_MS / 1000.0))

    frames = frame_signal(emphasized, frame_length, hop_length)
    window = np.hamming(frame_length).astype(np.float32)
    windowed_frames = frames * window[None, :]

    # Dynamic FFT size: smallest power of two >= frame length.
    n_fft = 1 << (frame_length - 1).bit_length()

    spectrum = np.fft.rfft(windowed_frames, n=n_fft, axis=1)
    magnitude = np.abs(spectrum).astype(np.float32)
    power = np.square(magnitude)

    mel_filters = build_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
    )

    mel_magnitude = magnitude @ mel_filters.T
    mel_power = power @ mel_filters.T

    log_mel_magnitude = np.log(np.maximum(mel_magnitude, EPSILON))
    log_mel_power = np.log(np.maximum(mel_power, EPSILON))

    mfmc = log_mel_magnitude
    mfcc = dct(
        log_mel_power,
        type=2,
        axis=1,
        norm="ortho",
    )[:, :n_mfcc]

    return (
        np.asarray(mfcc, dtype=np.float32),
        np.asarray(mfmc, dtype=np.float32),
    )


def extract_dataset(
    dataset_name: str,
    processed_root: Path = PROCESSED_ROOT,
    feature_root: Path = FEATURE_ROOT,
    preemphasis: float = PREEMPHASIS,
) -> tuple[int, int]:
    dataset_name = dataset_name.upper()
    if dataset_name not in DATASETS:
        raise ValueError(f"Dataset tidak didukung: {dataset_name}")

    source_dir = processed_root / dataset_name
    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Folder audio processed tidak ditemukan: {source_dir}"
        )

    audio_files = sorted(
        p for p in source_dir.rglob("*.wav") if p.is_file()
    )
    if not audio_files:
        raise FileNotFoundError(f"Tidak ada file WAV di: {source_dir}")

    mfcc_dir = feature_root / "MFCC" / dataset_name
    mfmc_dir = feature_root / "MFMC" / dataset_name

    rows = []
    success_count = 0
    failed_count = 0

    for source_path in tqdm(
        audio_files,
        desc=f"Ekstraksi {dataset_name}",
        unit="audio",
    ):
        relative = source_path.relative_to(source_dir)
        mfcc_path = (mfcc_dir / relative).with_suffix(".npz")
        mfmc_path = (mfmc_dir / relative).with_suffix(".npz")

        try:
            audio, sample_rate = sf.read(
                str(source_path),
                dtype="float32",
                always_2d=True,
            )

            if audio.size == 0:
                raise ValueError("Audio kosong.")

            mfcc, mfmc = extract_mfcc_mfmc(
                audio,
                int(sample_rate),
                preemphasis=preemphasis,
            )

            mfcc_path.parent.mkdir(parents=True, exist_ok=True)
            mfmc_path.parent.mkdir(parents=True, exist_ok=True)

            frame_length_samples = int(
                round(sample_rate * FRAME_LENGTH_MS / 1000.0)
            )
            hop_length_samples = int(
                round(sample_rate * FRAME_HOP_MS / 1000.0)
            )
            n_fft = 1 << (frame_length_samples - 1).bit_length()

            metadata = {
                "sample_rate": np.int32(sample_rate),
                "frame_length_ms": np.float32(FRAME_LENGTH_MS),
                "frame_hop_ms": np.float32(FRAME_HOP_MS),
                "frame_length_samples": np.int32(frame_length_samples),
                "hop_length_samples": np.int32(hop_length_samples),
                "n_fft": np.int32(n_fft),
                "n_mels": np.int32(N_MELS),
                "n_mfcc": np.int32(N_MFCC),
                "preemphasis": np.float32(preemphasis),
            }

            np.savez_compressed(mfcc_path, features=mfcc, **metadata)
            np.savez_compressed(mfmc_path, features=mfmc, **metadata)

            rows.append({
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "sample_rate": int(sample_rate),
                "mfcc_output": str(mfcc_path.relative_to(PROJECT_ROOT)),
                "mfmc_output": str(mfmc_path.relative_to(PROJECT_ROOT)),
                "n_frames": int(mfcc.shape[0]),
                "mfcc_dimensions": int(mfcc.shape[1]),
                "mfmc_dimensions": int(mfmc.shape[1]),
                "frame_length_samples": frame_length_samples,
                "hop_length_samples": hop_length_samples,
                "n_fft": n_fft,
                "status": "success",
                "error": "",
            })
            success_count += 1

        except Exception as exc:
            rows.append({
                "source": str(source_path.relative_to(PROJECT_ROOT)),
                "sample_rate": "",
                "mfcc_output": str(mfcc_path.relative_to(PROJECT_ROOT)),
                "mfmc_output": str(mfmc_path.relative_to(PROJECT_ROOT)),
                "n_frames": "",
                "mfcc_dimensions": "",
                "mfmc_dimensions": "",
                "frame_length_samples": "",
                "hop_length_samples": "",
                "n_fft": "",
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            failed_count += 1

    report_path = feature_root / f"feature_extraction_report_{dataset_name}.csv"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "source",
        "sample_rate",
        "mfcc_output",
        "mfmc_output",
        "n_frames",
        "mfcc_dimensions",
        "mfmc_dimensions",
        "frame_length_samples",
        "hop_length_samples",
        "n_fft",
        "status",
        "error",
    ]

    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nDataset     : {dataset_name}")
    print(f"Total audio : {len(audio_files)}")
    print(f"Berhasil    : {success_count}")
    print(f"Gagal       : {failed_count}")
    print(f"MFCC output : {mfcc_dir}")
    print(f"MFMC output : {mfmc_dir}")
    print(f"Laporan     : {report_path}")

    return success_count, failed_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Ekstraksi fitur frame-level MFCC dan MFMC dengan "
            "sample rate audio yang fleksibel."
        )
    )
    parser.add_argument(
        "--dataset",
        choices=("cremad", "ravdess", "all"),
        default="all",
    )
    parser.add_argument(
        "--processed-root",
        type=Path,
        default=PROCESSED_ROOT,
    )
    parser.add_argument(
        "--feature-root",
        type=Path,
        default=FEATURE_ROOT,
    )
    parser.add_argument(
        "--preemphasis",
        type=float,
        default=PREEMPHASIS,
        help="Koefisien pre-emphasis; default 0.0 agar sesuai deskripsi paper.",
    )
    args = parser.parse_args()

    datasets = (
        DATASETS
        if args.dataset == "all"
        else (args.dataset.upper(),)
    )

    total_success = 0
    total_failed = 0

    for name in datasets:
        success, failed = extract_dataset(
            name,
            args.processed_root,
            args.feature_root,
            args.preemphasis,
        )
        total_success += success
        total_failed += failed

    print("\n=== Ringkasan keseluruhan ===")
    print(f"Berhasil: {total_success}")
    print(f"Gagal   : {total_failed}")

    return 0 if total_failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
