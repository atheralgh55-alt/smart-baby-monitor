# Test the labeled wav files and write the csv report.
# The live microphone row is not counted in the accuracy.

import argparse
import csv
import time
import wave
from pathlib import Path

import numpy as np

from crying_module import SAMPLE_RATE, audio_monitor, classify_file, detect_audio

DATASET = Path(__file__).resolve().parent / "audio_dataset"
RESULTS = Path(__file__).resolve().parent / "test_results"

FOLDER_LABELS = {
    "crying": "BABY CRYING",
    "coughing": "BABY COUGHING",
    "laughing": "BABY LAUGHING",
    "other_sounds": "OTHER SOUND",
}

LABELS = [
    "BABY CRYING",
    "BABY COUGHING",
    "BABY LAUGHING",
    "OTHER SOUND",
    "SILENCE",
]


def expected_label(folder, filename):
    if filename.lower().startswith("silence"):
        return "SILENCE"
    return FOLDER_LABELS[folder]


def collect_files():
    rows = []
    for folder, _label in FOLDER_LABELS.items():
        directory = DATASET / folder
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.wav")):
            rows.append((path, expected_label(folder, path.name)))
    return rows


def write_wav(path, samples, sample_rate):
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def live_microphone_row():
    """Record a short live clip and also open then release the monitor."""
    import sounddevice as sd

    print("Recording 2 seconds from the default microphone...")
    capture_path = RESULTS / "live_microphone_capture.wav"
    try:
        recorded = sd.rec(
            int(2 * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
        )
        sd.wait()
        samples = np.squeeze(np.asarray(recorded, dtype=np.float32))
        write_wav(capture_path, samples, SAMPLE_RATE)
        result = detect_audio(samples, SAMPLE_RATE)
    except Exception as exc:
        return {
            "Audio filename": "live_microphone_capture.wav",
            "Actual category": "UNLABELED LIVE MICROPHONE",
            "Predicted category": "ERROR",
            "Confidence": "",
            "Result": "N/A",
            "Top model class": "",
            "Baby specific": "",
            "Notes": f"Microphone recording failed: {exc}",
        }

    print("Opening the monitor, then releasing the microphone...")
    started, start_message = audio_monitor.start()
    deadline = time.time() + 25
    snapshot = audio_monitor.snapshot()
    while time.time() < deadline:
        snapshot = audio_monitor.snapshot()
        if snapshot.get("microphone_error"):
            break
        if snapshot.get("microphone_active") and snapshot.get("event") not in ("STARTING", "NOT MONITORING"):
            break
        time.sleep(0.3)
    _stopped, stop_message = audio_monitor.stop()
    released = audio_monitor.snapshot()

    notes = (
        f"Unlabeled room recording saved to {capture_path.name}. "
        f"Monitor start: {start_message} "
        f"Monitor event while open: {snapshot.get('event')}. "
        f"After stop, microphone_active={released.get('microphone_active')}. {stop_message}"
    )
    if snapshot.get("microphone_error"):
        notes += f" Monitor error: {snapshot['microphone_error']}"

    return {
        "Audio filename": capture_path.name,
        "Actual category": "UNLABELED LIVE MICROPHONE",
        "Predicted category": result["event"],
        "Confidence": f"{result['confidence']:.4f}",
        "Result": "N/A",
        "Top model class": result.get("top_class") or "",
        "Baby specific": "" if result.get("baby_specific") is None else str(result["baby_specific"]),
        "Notes": notes,
    }


def confusion_matrix(evaluated):
    matrix = {actual: {predicted: 0 for predicted in LABELS} for actual in LABELS}
    for row in evaluated:
        actual = row["Actual category"]
        predicted = row["Predicted category"]
        if actual in matrix and predicted in matrix[actual]:
            matrix[actual][predicted] += 1
        elif actual in matrix:
            matrix[actual][predicted] = matrix[actual].get(predicted, 0) + 1
    return matrix


def write_matrix(path, matrix):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Actual \\ Predicted"] + LABELS)
        for actual in LABELS:
            writer.writerow([actual] + [matrix[actual].get(predicted, 0) for predicted in LABELS])


def main():
    parser = argparse.ArgumentParser(description="Test baby-sound classification.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Also record the laptop microphone and check that monitoring can start and stop.",
    )
    args = parser.parse_args()

    files = collect_files()
    if not files:
        print(f"No WAV files found in {DATASET}.")
        return

    RESULTS.mkdir(parents=True, exist_ok=True)
    report_rows = []

    for path, actual in files:
        try:
            result = classify_file(path)
            predicted = result["event"]
            correct = predicted == actual
            report_rows.append({
                "Audio filename": path.name,
                "Actual category": actual,
                "Predicted category": predicted,
                "Confidence": f"{result['confidence']:.4f}",
                "Result": "Correct" if correct else "Incorrect",
                "Top model class": result.get("top_class") or "",
                "Baby specific": "" if result.get("baby_specific") is None else str(result["baby_specific"]),
                "Notes": result.get("limitation") or "",
            })
            print(f"{path.name}: actual={actual} predicted={predicted} ({report_rows[-1]['Result']})")
        except Exception as exc:
            report_rows.append({
                "Audio filename": path.name,
                "Actual category": actual,
                "Predicted category": "ERROR",
                "Confidence": "",
                "Result": "Incorrect",
                "Top model class": "",
                "Baby specific": "",
                "Notes": str(exc),
            })
            print(f"{path.name}: ERROR {exc}")

    if args.live:
        report_rows.append(live_microphone_row())
        print(report_rows[-1]["Notes"])

    report_path = RESULTS / "audio_test_report.csv"
    fieldnames = [
        "Audio filename",
        "Actual category",
        "Predicted category",
        "Confidence",
        "Result",
        "Top model class",
        "Baby specific",
        "Notes",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report_rows)

    evaluated = [
        row for row in report_rows
        if row["Result"] in ("Correct", "Incorrect") and row["Actual category"] in LABELS
    ]
    correct_count = sum(1 for row in evaluated if row["Result"] == "Correct")
    total = len(evaluated)
    accuracy = (correct_count / total) if total else 0.0

    # Same accuracy when silence and other sounds count as one group.
    def collapse(label):
        if label in ("OTHER SOUND", "SILENCE"):
            return "OTHER / SILENCE"
        return label

    collapsed_correct = sum(
        1 for row in evaluated if collapse(row["Predicted category"]) == collapse(row["Actual category"])
    )

    matrix = confusion_matrix(evaluated)
    matrix_path = RESULTS / "confusion_matrix.csv"
    write_matrix(matrix_path, matrix)

    per_class = []
    for label in LABELS:
        class_rows = [row for row in evaluated if row["Actual category"] == label]
        if not class_rows:
            continue
        hits = sum(1 for row in class_rows if row["Result"] == "Correct")
        per_class.append(f"{label}: {hits}/{len(class_rows)} ({hits / len(class_rows):.1%})")

    summary_lines = [
        f"Labeled clips evaluated: {total}",
        f"Correct: {correct_count}",
        f"Incorrect: {total - correct_count}",
        f"Exact accuracy: {accuracy:.1%}" if total else "Exact accuracy: not calculated (no labeled clips)",
        f"Accuracy with silence grouped into other sounds: {collapsed_correct / total:.1%}" if total else "",
        "Per-class accuracy:",
        *per_class,
        "",
        "Confusion matrix (rows are the actual category, columns are the prediction):",
    ]
    header = "Actual".ljust(16) + "".join(label[:12].ljust(14) for label in LABELS)
    summary_lines.append(header)
    for actual in LABELS:
        summary_lines.append(
            actual.ljust(16) + "".join(str(matrix[actual].get(predicted, 0)).ljust(14) for predicted in LABELS)
        )
    summary_lines.append("")
    summary_lines.append(f"Report: {report_path.relative_to(RESULTS.parent)}")
    summary_lines.append(f"Matrix: {matrix_path.relative_to(RESULTS.parent)}")

    summary = "\n".join(line for line in summary_lines if line is not None)
    (RESULTS / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print()
    print(summary)


if __name__ == "__main__":
    main()
