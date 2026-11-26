import argparse
import json
from pathlib import Path

import tensorflow as tf

from datasets import load_dataset, save_labels
from model import build_model


def train(language, epochs, batch_size, data_dir, model_dir, results_dir):
    # Load the dataset and character mapping
    train_data, validation, _, labels = load_dataset(language, data_dir, batch_size)

    # Output directories
    model_dir = Path(model_dir)
    results_dir = Path(results_dir) / language

    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Build a CNN with one output neuron per character
    model = build_model(len(labels))

    # Save the model with the highest validation accuracy
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_dir / f"{language}.keras",
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
    )

    # Train the CNN and evaluate it after each epoch
    history = model.fit(
        train_data,
        validation_data=validation,
        epochs=epochs,
        callbacks=[checkpoint],
    )

    # Save the mapping between output neurons and characters
    save_labels(model_dir / f"{language}_labels.json", labels)

    # Save training metrics for evaluation and plotting
    (results_dir / "training.json").write_text(
        json.dumps({"history": history.history}, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--language", choices=["english", "bulgarian", "all"], default="all"
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--results-dir", default="results")

    args = parser.parse_args()

    languages = ["english", "bulgarian"] if args.language == "all" else [args.language]

    for language in languages:
        train(
            language,
            args.epochs,
            args.batch_size,
            args.data_dir,
            args.model_dir,
            args.results_dir,
        )


if __name__ == "__main__":
    main()
