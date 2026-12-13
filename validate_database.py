"""
validate_database.py

Validates references/insect_features.json created by database_builder.py.
This script does not modify the database or delete recordings.

Run from the project folder:
    python3 validate_database.py
"""

import json
import math
import statistics
from pathlib import Path

DATABASE_FILE = Path("references") / "insect_features.json"
EXPECTED_CATEGORIES = ("Bee", "Cricket", "Mosquito")

# Numeric feature fields expected from database_builder.py.
REQUIRED_FEATURES = (
    "duration_seconds",
    "sample_rate_hz",
    "rms_amplitude",
    "peak_amplitude",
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


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def median_absolute_deviation(values):
    """Return MAD, a robust measure of spread."""
    center = statistics.median(values)
    return statistics.median(abs(value - center) for value in values)


def load_database(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find {path}. Run database_builder.py first, "
            "and make sure you are in the project folder."
        )
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict):
        raise ValueError("The JSON root must be an object.")
    if not isinstance(data.get("categories"), dict):
        raise ValueError("The JSON file is missing the 'categories' object.")
    return data


def validate_record(category, record, project_root):
    problems = []
    filename = record.get("file_name", "(unnamed recording)")
    features = record.get("features")

    if not isinstance(features, dict):
        return filename, ["Missing or invalid 'features' object."], None

    for field in REQUIRED_FEATURES:
        value = features.get(field)
        if not is_number(value):
            problems.append(f"Missing/non-numeric {field}")

    duration = features.get("duration_seconds")
    if is_number(duration) and duration <= 0:
        problems.append("Duration must be greater than zero")

    sample_rate = features.get("sample_rate_hz")
    if is_number(sample_rate) and sample_rate < 8000:
        problems.append("Sample rate is below 8000 Hz")

    rms = features.get("rms_amplitude")
    peak = features.get("peak_amplitude")
    if is_number(rms) and not 0 <= rms <= 1:
        problems.append("RMS amplitude is outside the expected 0–1 range")
    if is_number(peak) and not 0 <= peak <= 1:
        problems.append("Peak amplitude is outside the expected 0–1 range")
    if is_number(rms) and is_number(peak) and rms > peak + 1e-9:
        problems.append("RMS amplitude is greater than peak amplitude")

    flatness = features.get("spectral_flatness")
    if is_number(flatness) and not 0 <= flatness <= 1:
        problems.append("Spectral flatness is outside the expected 0–1 range")

    shares = features.get("band_energy_shares")
    if not isinstance(shares, dict):
        problems.append("Missing/invalid band_energy_shares")
    else:
        for field in BAND_FIELDS:
            value = shares.get(field)
            if not is_number(value):
                problems.append(f"Missing/non-numeric band share: {field}")
            elif not 0 <= value <= 1:
                problems.append(f"Band share outside 0–1: {field}")

    peaks = features.get("strongest_spectral_peaks")
    if not isinstance(peaks, list) or not peaks:
        problems.append("Missing/empty strongest_spectral_peaks")
    else:
        for index, peak_item in enumerate(peaks):
            if not isinstance(peak_item, dict):
                problems.append(f"Invalid spectral peak entry at index {index}")
                continue
            if not is_number(peak_item.get("frequency_hz")):
                problems.append(f"Invalid peak frequency at index {index}")
            if not is_number(peak_item.get("relative_power")):
                problems.append(f"Invalid relative power at index {index}")

    relative_path = record.get("relative_path")
    if relative_path:
        audio_path = project_root / relative_path
        if not audio_path.exists():
            problems.append(f"Audio file not found at {relative_path}")
    else:
        problems.append("Missing relative_path")

    # Candidate pulse events are deliberately not validated as true cricket chirps.
    # The builder itself labels these as candidate events only.
    return filename, problems, features


def print_category_summary(category, records):
    print(f"\n{category}: {len(records)} recording(s)")
    if not records:
        print("  No records found.")
        return

    fields = (
        ("dominant_frequency_hz", "Dominant frequency"),
        ("spectral_centroid_hz", "Spectral centroid"),
        ("spectral_bandwidth_hz", "Spectral bandwidth"),
        ("spectral_flatness", "Spectral flatness"),
    )
    for field, label in fields:
        values = [
            record["features"].get(field)
            for record in records
            if isinstance(record.get("features"), dict)
            and is_number(record["features"].get(field))
        ]
        if values:
            print(
                f"  {label}: median {statistics.median(values):.2f}, "
                f"min {min(values):.2f}, max {max(values):.2f}"
            )


def find_potential_outliers(category, records):
    """Flag large within-category deviations; never reject a reference automatically."""
    fields = (
        "dominant_frequency_hz",
        "spectral_centroid_hz",
        "spectral_bandwidth_hz",
        "spectral_flatness",
    )
    flags = []

    for field in fields:
        available = []
        for record in records:
            features = record.get("features", {})
            value = features.get(field) if isinstance(features, dict) else None
            if is_number(value):
                available.append((record.get("file_name", "(unnamed)"), float(value)))

        if len(available) < 4:
            continue

        values = [value for _, value in available]
        center = statistics.median(values)
        mad = median_absolute_deviation(values)

        # With zero MAD, only report values clearly different from the median.
        for filename, value in available:
            if mad > 0:
                modified_z = 0.6745 * abs(value - center) / mad
                unusual = modified_z > 3.5
            else:
                unusual = (
                    center > 0 and abs(value - center) / max(abs(center), 1e-12) > 2.0
                ) or (center == 0 and value != 0)

            if unusual:
                flags.append((filename, field, value, center))

    return flags


def main():
    project_root = Path.cwd()
    try:
        data = load_database(DATABASE_FILE)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        print(f"[ERROR] {error}")
        return 1

    categories = data["categories"]
    print("=" * 64)
    print("INSECT SOUND DATABASE VALIDATION")
    print("=" * 64)
    print(f"Database: {DATABASE_FILE}")
    print(f"Schema version: {data.get('schema_version', 'unknown')}")

    total_records = 0
    issue_count = 0
    all_category_records = {}

    for category in EXPECTED_CATEGORIES:
        category_data = categories.get(category)
        if not isinstance(category_data, dict):
            print(f"\n[ERROR] Category '{category}' is missing or invalid.")
            issue_count += 1
            all_category_records[category] = []
            continue

        records = category_data.get("recordings", [])
        if not isinstance(records, list):
            print(f"\n[ERROR] '{category}.recordings' must be a list.")
            issue_count += 1
            records = []

        all_category_records[category] = records
        total_records += len(records)
        print_category_summary(category, records)

        for record in records:
            if not isinstance(record, dict):
                print("  [ERROR] Invalid recording entry (not an object).")
                issue_count += 1
                continue

            filename, problems, features = validate_record(
                category, record, project_root
            )
            if problems:
                issue_count += len(problems)
                print(f"  [CHECK] {filename}")
                for problem in problems:
                    print(f"         - {problem}")
            else:
                print(f"  [OK] {filename}: required fields and file path found")

        outliers = find_potential_outliers(category, records)
        if outliers:
            print("  Potential within-category outliers (review manually):")
            for filename, field, value, center in outliers:
                print(
                    f"    [REVIEW] {filename}: {field}={value:.3f}; "
                    f"category median={center:.3f}"
                )

    extra_categories = sorted(set(categories) - set(EXPECTED_CATEGORIES))
    if extra_categories:
        print("\n[NOTE] Extra categories found:", ", ".join(extra_categories))

    print("\n" + "=" * 64)
    print(f"Total recordings checked: {total_records}")
    print(f"Validation issues: {issue_count}")
    print("=" * 64)

    if issue_count:
        print("Result: Review the listed issues before using these references.")
    else:
        print("Result: Required database structure and file checks passed.")

    print(
        "\nImportant: Statistical outliers are only review warnings. "
        "They are not proof that a recording is mislabeled. "
        "Candidate cricket pulse events are not confirmed chirp counts."
    )
    print(
        "This validator does not classify insects, change thresholds, "
        "or modify insect_features.json."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
