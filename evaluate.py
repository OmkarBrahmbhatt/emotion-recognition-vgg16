"""
Evaluate a trained emotion model on the FER-2013 test set.

Reports real 7-class accuracy, per-class precision/recall/F1, and a confusion
matrix. Writes results/metrics.json and results/confusion_matrix.png.

Usage:
    python evaluate.py --model model.h5 --test-dir dataset/test
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import load_model  # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="model.h5", help="trained model file")
    parser.add_argument("--test-dir", default=os.path.join("dataset", "test"), help="folder with one sub-folder per emotion")
    parser.add_argument("--out", default="results", help="where to write metrics and plots")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    model = load_model(args.model, compile=False)

    # Same preprocessing as training; shuffle=False keeps predictions aligned with labels
    test_data = ImageDataGenerator(rescale=1.0 / 255).flow_from_directory(
        args.test_dir, target_size=(48, 48), class_mode="categorical",
        batch_size=args.batch_size, shuffle=False,
    )
    expected = {name.lower(): i for i, name in enumerate(EMOTIONS)}
    if test_data.class_indices != expected:
        raise SystemExit(f"Test folders {test_data.class_indices} don't match expected {expected}")

    y_true = test_data.classes
    y_pred = np.argmax(model.predict(test_data, verbose=1), axis=1)

    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=range(len(EMOTIONS)), target_names=EMOTIONS,
                                   digits=3, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(EMOTIONS)))

    os.makedirs(args.out, exist_ok=True)
    metrics = {
        "test_images": int(len(y_true)),
        "accuracy": round(float(accuracy), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "per_class": {e: {k: round(float(v), 4) for k, v in report[e].items()} for e in EMOTIONS},
        "confusion_matrix": cm.tolist(),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS, ax=ax)
    ax.set_title(f"FER-2013 test set: accuracy {accuracy:.1%}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "confusion_matrix.png"), dpi=150)

    print(classification_report(y_true, y_pred, labels=range(len(EMOTIONS)), target_names=EMOTIONS,
                                digits=3, zero_division=0))
    print(f"Accuracy: {accuracy:.4f}   Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Saved {args.out}/metrics.json and {args.out}/confusion_matrix.png")


if __name__ == "__main__":
    main()
