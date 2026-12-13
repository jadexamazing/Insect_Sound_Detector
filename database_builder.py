"""
Build a local reference database for Bee, Cricket, and Mosquito recordings.

This script performs mathematical feature extraction only:
- No machine learning
- No audio filtering or noise cancellation
- No audio reconstruction

Folder layout:
InsectSoundDetector/
    database_builder.py
    database/
        bee/
            bee_01.wav
        cricket/
            cricket_01.wav
        mosquito/
            mosquito_01.wav

Run from the project folder:
    python database_builder.py

Output:
    references/insect_features.json

Dependencies:
    pip install numpy scipy soundfile
"""

from pathlib import Path
import json
import warnings

import numpy as np
from scipy import signal
from scipy.io import wavfile

try:
    import soundfile as sf
except ImportError:
    sf = None


ROOT = Path(__file__).resolve().parent
DATABASE_DIR = ROOT / "database"
OUTPUT_FILE = ROOT / "references" / "insect_features.json"

INSECT_FOLDERS = {
    "bee": "Bee",
    "cricket": "Cricket",
    "mosquito": "Mosquito",
}

SUPPORTED_EXTENSIONS = {".wav", ".flac", ".ogg", ".mp3"}
EPS = 1e-18


def load_audio(path: Path):
    """Load audio as mono float samples without applying a filter."""
    if sf is not None:
        try:
            audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            return audio.astype(np.float64), int(sample_rate)
        except Exception:
            # WAV fallback below; other formats need a working soundfile/libsndfile.
            pass

    if path.suffix.lower() == ".wav":
        sample_rate, raw = wavfile.read(str(path))
        original_dtype = raw.dtype
        if raw.ndim == 2:
            raw = raw.astype(np.float64).mean(axis=1)
        else:
            raw = raw.astype(np.float64)

        if np.issubdtype(original_dtype, np.integer):
            info = np.iinfo(original_dtype)
            scale = max(abs(info.min), info.max)
            audio = raw / scale
        else:
            audio = raw
        return audio, int(sample_rate)

    raise RuntimeError(
        f"Cannot read {path.name}. Install soundfile with "
        "'pip install soundfile' (and use a supported audio format)."
    )


def band_energy_share(freqs, power, low, high, nyquist_limit):
    upper = min(high, nyquist_limit)
    mask = (freqs >= low) & (freqs <= upper)
    total = float(np.sum(power)) + EPS
    return float(np.sum(power[mask]) / total)


def dominant_frequency(freqs, power, low=80.0, high=12000.0, nyquist_limit=12000.0):
    upper = min(high, nyquist_limit)
    mask = (freqs >= low) & (freqs <= upper)
    if not np.any(mask):
        return None
    local_power = power[mask]
    if not np.any(local_power > EPS):
        return None
    return float(freqs[mask][int(np.argmax(local_power))])


def spectral_features(audio, sample_rate):
    """Measure spectrum and temporal envelopes from the original recording."""
    audio = np.asarray(audio, dtype=np.float64).reshape(-1)
    if audio.size < 1024:
        raise ValueError("Recording is too short; use at least 1024 samples.")
    if not np.isfinite(audio).all():
        raise ValueError("Recording contains invalid numeric samples.")

    # Remove DC offset for measurement only. No filtering is performed.
    measured = audio - np.mean(audio)
    duration = len(measured) / sample_rate
    rms = float(np.sqrt(np.mean(measured ** 2)))
    peak_amplitude = float(np.max(np.abs(measured)))

    nperseg = min(4096, len(measured))
    if nperseg < 256:
        raise ValueError("Recording is too short for spectral analysis.")
    noverlap = nperseg - nperseg // 4

    freqs, times, stft = signal.stft(
        measured,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    power = np.mean(np.abs(stft) ** 2, axis=1)
    usable = (freqs >= 20) & (freqs <= min(12000, sample_rate * 0.48))
    f = freqs[usable]
    p = power[usable]

    if not len(f) or float(np.sum(p)) <= EPS:
        raise ValueError("Recording is silent or has no usable spectral energy.")

    total = float(np.sum(p)) + EPS
    centroid = float(np.sum(f * p) / total)
    bandwidth = float(np.sqrt(np.sum(((f - centroid) ** 2) * p) / total))
    cumulative = np.cumsum(p)
    rolloff_index = int(np.searchsorted(cumulative, 0.85 * cumulative[-1]))
    rolloff_85 = float(f[min(rolloff_index, len(f) - 1)])

    positive = p[p > EPS]
    if len(positive):
        geometric = float(np.exp(np.mean(np.log(positive))))
        arithmetic = float(np.mean(positive))
        flatness = geometric / (arithmetic + EPS)
    else:
        flatness = 0.0

    # List prominent spectral peaks (frequency and relative power).
    peaks, _ = signal.find_peaks(p)
    if len(peaks):
        strongest = peaks[np.argsort(p[peaks])[-10:][::-1]]
        peak_list = [
            {
                "frequency_hz": round(float(f[i]), 2),
                "relative_power": round(float(p[i] / (np.max(p) + EPS)), 5),
            }
            for i in strongest
        ]
    else:
        peak_list = []

    nyquist_limit = sample_rate * 0.48
    shares = {
        "bee_200_1500_hz": band_energy_share(f, p, 200, 1500, nyquist_limit),
        "mosquito_2000_3000_hz": band_energy_share(f, p, 2000, 3000, nyquist_limit),
        "cricket_3000_3500_hz": band_energy_share(f, p, 3000, 3500, nyquist_limit),
        "cricket_4000_5000_hz": band_energy_share(f, p, 4000, 5000, nyquist_limit),
    }

    # Cricket-like pulse measurements from the original audio's STFT energy.
    # These are candidate acoustic events, not guaranteed one-event-per-chirp counts.
    frame_size = max(256, int(round(sample_rate * 0.020)))
    hop = max(1, int(round(sample_rate * 0.010)))
    if len(measured) >= frame_size and sample_rate >= 8000:
        cf, ct, cz = signal.stft(
            measured,
            fs=sample_rate,
            window="hann",
            nperseg=frame_size,
            noverlap=frame_size - hop,
            boundary=None,
            padded=False,
        )
        cp = np.abs(cz) ** 2
        cricket_mask = (
            ((cf >= 3000) & (cf <= 3500))
            | ((cf >= 4000) & (cf <= min(5000, sample_rate * 0.48)))
        )
        if np.any(cricket_mask):
            envelope = np.sqrt(np.sum(cp[cricket_mask], axis=0))
            median = float(np.median(envelope))
            mad = float(np.median(np.abs(envelope - median)))
            threshold = max(median + 3.0 * mad, float(np.max(envelope)) * 0.22, 1e-12)
            active = envelope >= threshold

            # Join gaps no longer than 20 ms.
            max_gap_frames = 2
            i = 0
            while i < len(active):
                if active[i]:
                    i += 1
                    continue
                gap_start = i
                while i < len(active) and not active[i]:
                    i += 1
                if gap_start > 0 and i < len(active) and i - gap_start <= max_gap_frames:
                    active[gap_start:i] = True

            edges = np.diff(np.r_[False, active, False].astype(int))
            starts = np.flatnonzero(edges == 1)
            ends = np.flatnonzero(edges == -1)
            durations = (ends - starts) * hop / sample_rate
            candidate_events = [
                (int(start), int(end))
                for start, end, event_duration in zip(starts, ends, durations)
                if 0.025 <= event_duration <= 0.60
            ]

            # Merge fragments separated by <= 80 ms.
            merged = []
            for start, end in candidate_events:
                if merged and (start - merged[-1][1]) * hop / sample_rate <= 0.08:
                    merged[-1] = (merged[-1][0], end)
                else:
                    merged.append((start, end))
            event_count = len(merged)
            event_durations = [
                round((end - start) * hop / sample_rate, 4)
                for start, end in merged
            ]
        else:
            event_count = 0
            event_durations = []
    else:
        event_count = 0
        event_durations = []

    return {
        "duration_seconds": round(duration, 3),
        "sample_rate_hz": int(sample_rate),
        "rms_amplitude": round(rms, 8),
        "peak_amplitude": round(peak_amplitude, 8),
        "dominant_frequency_hz": (
            round(dominant_frequency(f, p, nyquist_limit=nyquist_limit), 2)
            if dominant_frequency(f, p, nyquist_limit=nyquist_limit) is not None
            else None
        ),
        "spectral_centroid_hz": round(centroid, 2),
        "spectral_bandwidth_hz": round(bandwidth, 2),
        "spectral_rolloff_85_hz": round(rolloff_85, 2),
        "spectral_flatness": round(float(flatness), 6),
        "band_energy_shares": {k: round(float(v), 6) for k, v in shares.items()},
        "strongest_spectral_peaks": peak_list,
        "cricket_candidate_pulse_events": int(event_count),
        "cricket_candidate_event_durations_seconds": event_durations,
        "measurement_note": (
            "Features measured from the original recording. Candidate pulse events "
            "are not validated cricket chirp counts."
        ),
    }


def summarize(records):
    """Create simple descriptive ranges from the recordings in one category."""
    numeric_keys = [
        "dominant_frequency_hz",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_rolloff_85_hz",
        "spectral_flatness",
    ]
    summary = {}
    for key in numeric_keys:
        values = [
            r["features"][key]
            for r in records
            if r["features"].get(key) is not None
        ]
        if values:
            summary[key] = {
                "median": round(float(np.median(values)), 4),
                "minimum": round(float(np.min(values)), 4),
                "maximum": round(float(np.max(values)), 4),
            }

    share_keys = sorted({
        key
        for r in records
        for key in r["features"]["band_energy_shares"]
    })
    summary["band_energy_shares"] = {}
    for key in share_keys:
        values = [r["features"]["band_energy_shares"][key] for r in records]
        summary["band_energy_shares"][key] = {
            "median": round(float(np.median(values)), 6),
            "minimum": round(float(np.min(values)), 6),
            "maximum": round(float(np.max(values)), 6),
        }
    return summary


def main():
    # Create the three category folders automatically if they do not exist.
    for folder_name in INSECT_FOLDERS:
        (DATABASE_DIR / folder_name).mkdir(parents=True, exist_ok=True)

    database = {
        "schema_version": 1,
        "created_by": "database_builder.py",
        "method": "Mathematical DSP feature extraction; no machine learning or filtering.",
        "categories": {},
    }

    total_files = 0
    errors = []

    for folder_name, display_name in INSECT_FOLDERS.items():
        folder = DATABASE_DIR / folder_name
        records = []

        if not folder.exists():
            warnings.warn(f"Missing folder: {folder}")
            database["categories"][display_name] = {
                "recording_count": 0,
                "summary": {},
                "recordings": [],
            }
            continue

        audio_files = sorted(
            p for p in folder.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )

        for path in audio_files:
            try:
                audio, sample_rate = load_audio(path)
                features = spectral_features(audio, sample_rate)
                records.append({
                    "file_name": path.name,
                    "relative_path": str(path.relative_to(ROOT)),
                    "features": features,
                })
                total_files += 1
                print(
                    f"[OK] {display_name}: {path.name} "
                    f"({features['duration_seconds']} s, "
                    f"peak {features['dominant_frequency_hz']} Hz)"
                )
            except Exception as exc:
                errors.append(f"{path}: {exc}")
                print(f"[SKIP] {path.name}: {exc}")

        database["categories"][display_name] = {
            "recording_count": len(records),
            "summary": summarize(records),
            "recordings": records,
        }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8") as file:
        json.dump(database, file, indent=2, ensure_ascii=False)

    print("\nDatabase build complete.")
    print(f"Recordings processed: {total_files}")
    print(f"Output: {OUTPUT_FILE}")
    for category, info in database["categories"].items():
        print(f"  {category}: {info['recording_count']} recording(s)")

    if errors:
        print(f"\nFiles skipped: {len(errors)}")
        for error in errors:
            print(f"  - {error}")

    if total_files == 0:
        print(
            "\nNo recordings were processed. Check the folder names and install "
            "the required audio libraries."
        )


if __name__ == "__main__":
    main()
