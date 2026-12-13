"""Database-based mathematical insect matching.

No machine learning, audio filtering, noise cancellation, or reconstruction.
Reference features are loaded from references/insect_features.json.
"""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
from scipy import signal

EPS = 1e-18
ROOT = Path(__file__).resolve().parent
DATABASE_FILE = ROOT / "references" / "insect_features.json"
CATEGORIES = ("Bee", "Cricket", "Mosquito")

FEATURE_FIELDS = (
    "dominant_frequency_hz",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_rolloff_85_hz",
    "spectral_flatness",
)
BAND_FIELDS = (
    "bee_200_1500_hz",
    "mosquito_2000_3000_hz",
    "cricket_3000_3500_hz",
    "cricket_4000_5000_hz",
)


@dataclass
class Detection:
    label: str
    frequency: float | None
    dominant: float | None
    reason: str
    frequencies: np.ndarray
    spectrum_db: np.ndarray
    best_distance: float = float("inf")
    margin: float = 0.0


def _load_reference_database(path=DATABASE_FILE):
    if not path.exists():
        raise FileNotFoundError(
            f"Reference database not found: {path}\n"
            "Place insect_features.json inside the project's references folder."
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    categories = data.get("categories")
    if not isinstance(categories, dict):
        raise ValueError("The reference JSON is missing its categories object.")

    references = {}
    for category in CATEGORIES:
        group = categories.get(category)
        if not isinstance(group, dict):
            raise ValueError(f"Reference JSON is missing category: {category}")
        rows = []
        for record in group.get("recordings", []):
            features = record.get("features", {})
            try:
                vector = _feature_vector(features)
            except (KeyError, TypeError, ValueError):
                continue
            rows.append((record.get("file_name", "unnamed recording"), vector))
        if not rows:
            raise ValueError(f"No usable reference recordings found for {category}.")
        references[category] = rows

    return references


def _feature_vector(features):
    """Return a stable feature vector using the database builder's fields."""
    hz = [float(features[k]) for k in FEATURE_FIELDS]
    shares = features["band_energy_shares"]
    band = [float(shares[k]) for k in BAND_FIELDS]
    if not np.isfinite(hz + band).all() or min(hz) <= 0:
        raise ValueError("Invalid spectral feature values.")
    if any(v < 0 or v > 1.00001 for v in band):
        raise ValueError("Band-energy share is outside its expected range.")
    # Log scaling prevents large Hz-valued features from dominating.
    # Arcsine-square-root scaling is suitable for proportions.
    return np.asarray(
        [*(np.log10(hz)), *(np.arcsin(np.sqrt(np.clip(band, 0, 1))))],
        dtype=float,
    )


def _extract_features(audio, sample_rate):
    """Use the same spectral measurements and STFT settings as database_builder.py."""
    x = np.asarray(audio, dtype=np.float64).reshape(-1)
    if x.size < 1024 or not np.isfinite(x).all():
        raise ValueError("Expected at least 1024 finite mono audio samples.")
    if sample_rate < 8000:
        raise ValueError("Microphone sample rate must be at least 8000 Hz.")

    measured = x - np.mean(x)  # DC-offset removal for measurement only
    nperseg = min(4096, len(measured))
    noverlap = nperseg - nperseg // 4
    freqs, _, stft = signal.stft(
        measured, fs=sample_rate, window="hann", nperseg=nperseg,
        noverlap=noverlap, boundary=None, padded=False
    )
    power = np.mean(np.abs(stft) ** 2, axis=1)
    usable = (freqs >= 20) & (freqs <= min(12000, sample_rate * 0.48))
    f, p = freqs[usable], power[usable]
    if not len(f) or float(np.sum(p)) <= EPS:
        raise ValueError("Audio is silent or has no usable spectral energy.")

    total = float(np.sum(p)) + EPS
    centroid = float(np.sum(f * p) / total)
    bandwidth = float(np.sqrt(np.sum(((f - centroid) ** 2) * p) / total))
    cumulative = np.cumsum(p)
    rolloff = float(f[min(int(np.searchsorted(cumulative, .85 * cumulative[-1])), len(f)-1)])
    positive = p[p > EPS]
    flatness = (
        float(np.exp(np.mean(np.log(positive))) / (np.mean(positive) + EPS))
        if len(positive) else 0.0
    )
    dominant_mask = (f >= 80) & (f <= min(12000, sample_rate * .48))
    dominant = float(f[dominant_mask][np.argmax(p[dominant_mask])]) if np.any(dominant_mask) else None

    def share(low, high):
        mask = (f >= low) & (f <= min(high, sample_rate * .48))
        return float(np.sum(p[mask]) / total)

    features = {
        "dominant_frequency_hz": dominant,
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_rolloff_85_hz": rolloff,
        "spectral_flatness": flatness,
        "band_energy_shares": {
            "bee_200_1500_hz": share(200, 1500),
            "mosquito_2000_3000_hz": share(2000, 3000),
            "cricket_3000_3500_hz": share(3000, 3500),
            "cricket_4000_5000_hz": share(4000, 5000),
        },
    }
    return features, f, 10 * np.log10(p + EPS), dominant


def _distance_scale(references):
    vectors = np.vstack([v for rows in references.values() for _, v in rows])
    # A robust global scale gives every feature a comparable contribution.
    q25, q75 = np.percentile(vectors, [25, 75], axis=0)
    scale = q75 - q25
    fallback = np.std(vectors, axis=0)
    scale = np.where(scale > 1e-6, scale, fallback)
    return np.where(scale > 1e-6, scale, 1.0)


def classify(features, references=None):
    """Compare a live feature vector with each individual reference recording."""
    references = references or REFERENCE_DATABASE
    query = _feature_vector(features)
    scale = _distance_scale(references)
    category_scores = {}
    nearest_files = {}

    for category, rows in references.items():
        distances = []
        for filename, ref_vector in rows:
            # RMS standardized difference, with a small robustness cap.
            delta = np.abs((query - ref_vector) / scale)
            distance = float(np.sqrt(np.mean(np.minimum(delta, 6.0) ** 2)))
            distances.append((distance, filename))
        distances.sort()
        # Use the nearest individual reference. This preserves unusual but valid
        # examples (including bee0.wav) instead of averaging them toward the class center.
        category_scores[category] = float(distances[0][0])
        nearest_files[category] = distances[0][1]

    ranked = sorted(category_scores.items(), key=lambda item: item[1])
    winner, best = ranked[0]
    second = ranked[1][1]
    margin = second - best

    # Conservative initial rejection thresholds. They must be checked against
    # real live tests; the reference set contains only positive insect examples.
    if best > 2.5 or margin < 0.15:
        return "Unknown Insect", best, margin, category_scores, nearest_files
    return winner, best, margin, category_scores, nearest_files


REFERENCE_DATABASE = _load_reference_database()


def analyze(audio, sample_rate):
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("Expected mono microphone audio.")
    if len(x) < 1024 or not np.isfinite(x).all():
        raise ValueError("Expected at least 1024 finite audio samples.")

    features, frequencies, spectrum_db, dominant = _extract_features(x, sample_rate)
    if float(np.sqrt(np.mean((x - np.mean(x)) ** 2))) < 1e-7:
        return Detection(
            "Unknown Insect", None, dominant, "Signal is too weak or silent.",
            frequencies, spectrum_db
        )

    label, best, margin, scores, nearest = classify(features)
    frequency = dominant if label != "Unknown Insect" else None
    ranking = sorted(scores.items(), key=lambda item: item[1])
    detail = (
        f"Closest reference: {nearest[ranking[0][0]]} ({ranking[0][0]}). "
        f"Match distance {best:.2f}; separation from next category {margin:.2f}. "
        "This is a preliminary mathematical match, not a validated accuracy score."
    )
    if label == "Unknown Insect":
        detail = (
            f"No category passed the current confidence checks. "
            f"Closest was {ranking[0][0]} ({best:.2f}); "
            f"next was {ranking[1][0]} ({ranking[1][1]:.2f})."
        )
    return Detection(label, frequency, dominant, detail, frequencies, spectrum_db, best, margin)
