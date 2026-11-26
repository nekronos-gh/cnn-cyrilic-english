import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    confusion_matrix,
)

from datasets import load_dataset


def plot_history(history, output):
    # Plot training and validation metrics across epochs
    for metric in ["accuracy", "loss"]:
        epochs = range(1, len(history[metric]) + 1)

        plt.figure()
        plt.plot(epochs, history[metric], label="Training")
        plt.plot(epochs, history[f"val_{metric}"], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.savefig(output / f"{metric}.png")
        plt.close()


def evaluate(language, data_dir, model_dir, results_dir):
    # Load the trained model and test dataset
    model_path = Path(model_dir) / f"{language}.keras"
    model = tf.keras.models.load_model(model_path)

    _, _, test, labels = load_dataset(language, data_dir)

    output = Path(results_dir) / language
    output.mkdir(parents=True, exist_ok=True)

    # Calculate loss and top-1 accuracy on unseen data
    loss, top_1_accuracy = model.evaluate(test, verbose=0)

    # Predict the probability of each character
    probabilities = model.predict(test, verbose=0)

    # Select the character with the highest probability
    predictions = np.argmax(probabilities, axis=1)

    # Extract the actual character IDs from the test dataset
    targets = np.concatenate(
        [np.asarray(labels_batch).reshape(-1) for _, labels_batch in test]
    ).astype(np.int32)

    class_ids = list(range(len(labels)))
    matrix = confusion_matrix(targets, predictions, labels=class_ids)
    top_3_indices = np.argpartition(probabilities, -3, axis=1)[:, -3:]
    top_3_accuracy = np.mean(np.any(top_3_indices == targets[:, None], axis=1))

    # Generate the confusion matrix
    fig, ax = plt.subplots(figsize=(10, 10))

    ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=labels).plot(
        include_values=False,
        cmap="Blues",
        ax=ax,
    )

    fig.savefig(output / "confusion_matrix.png")
    plt.close(fig)

    row_totals = np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay(
        confusion_matrix=matrix.astype(float) / row_totals,
        display_labels=labels,
    ).plot(
        include_values=False,
        cmap="Blues",
        ax=ax,
        colorbar=True,
    )
    ax.set_title("Normalized confusion matrix")
    fig.savefig(output / "confusion_matrix_normalized.png")
    plt.close(fig)

    # Plot the metrics recorded during training
    training = json.loads((output / "training.json").read_text())
    plot_history(training["history"], output)

    metrics = {
        "test_samples": int(len(targets)),
        "test_classes_present": int(np.unique(targets).size),
        "output_classes": len(labels),
        "top_1_accuracy": float(top_1_accuracy),
        "top_3_accuracy": float(top_3_accuracy),
        "test_loss": float(loss),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "model_parameters": int(model.count_params()),
    }

    (output / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.save(output / "confusion_matrix.npy", matrix)

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--language", choices=["english", "bulgarian", "all"], default="all"
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--results-dir", default="results")

    args = parser.parse_args()

    languages = ["english", "bulgarian"] if args.language == "all" else [args.language]

    results = {}

    for language in languages:
        results[language] = evaluate(
            language,
            args.data_dir,
            args.model_dir,
            args.results_dir,
        )

    # Save evaluation results
    report = json.dumps(results, indent=2, ensure_ascii=False)
    (Path(args.results_dir) / "metrics.json").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
