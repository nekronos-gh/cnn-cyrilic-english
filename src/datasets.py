import json
from pathlib import Path

import pandas as pd
import tensorflow as tf
import tensorflow_datasets as tfds

ENGLISH_LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
RUSSIAN_LABELS = list("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ")
BG_LETTERS = list("АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЬЮЯ")

# Map Russian character IDs to Bulgarian character IDs
BG_RUSSIAN_IDS = {
    RUSSIAN_LABELS.index(letter): index for index, letter in enumerate(BG_LETTERS)
}


def center_scale(image):
    # Find the coordinates of foreground pixels
    coords = tf.cast(tf.where(image[..., 0] > 0.08), tf.int32)

    # Select the bounding box surrounding the character
    top, left = tf.unstack(tf.reduce_min(coords, axis=0))
    bottom, right = tf.unstack(tf.reduce_max(coords, axis=0) + 1)
    image = image[top:bottom, left:right, :]

    # Resize while preserving aspect ratio
    image = tf.image.resize_with_pad(image, 20, 20)

    # Return the cropped image with 4 pixel border
    return tf.pad(image, [[4, 4], [4, 4], [0, 0]])


def prepare_dataset(dataset, preprocess, batch_size, training):
    # Preprocess once and cache the results in memory
    dataset = dataset.map(
        preprocess,
        num_parallel_calls=tf.data.AUTOTUNE,
    ).cache()

    # Shuffle training samples before each epoch
    if training:
        dataset = dataset.shuffle(20_000)

    # Group samples into batches and prepare them asynchronously
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def preprocess_emnist(image, label):
    # Correct the original EMNIST image orientation
    image = tf.transpose(image, [1, 0, 2])

    # Normalize pixel intensities to [0, 1]
    image = tf.cast(image, tf.float32) / 255.0

    # Convert labels from 1-26 to 0-25
    return center_scale(image), tf.cast(label, tf.int32) - 1


def load_english(data_dir, batch_size):
    builder = tfds.builder(
        "emnist/letters",
        data_dir=str(Path(data_dir) / "tensorflow_datasets"),
    )

    # Download only if the dataset has not already been prepared
    builder.download_and_prepare()

    datasets = []

    # Reserve 10% of the training data for validation
    for split in ["train[:90%]", "train[90%:]", "test"]:
        dataset = builder.as_dataset(
            split=split,
            as_supervised=True,
        )

        dataset = prepare_dataset(
            dataset,
            preprocess_emnist,
            batch_size,
            training=split == "train[:90%]",
        )

        datasets.append(dataset)

    train, validation, test = datasets
    return train, validation, test, ENGLISH_LABELS


def preprocess_cmnist(path, label):
    # Read the image as a single grayscale channel
    image = tf.io.decode_png(tf.io.read_file(path), channels=1)

    # Normalize and invert to obtain white letters on black.
    image = 1.0 - tf.cast(image, tf.float32) / 255.0

    return center_scale(image), label


def load_bulgarian(data_dir, batch_size):
    root = Path(data_dir) / "cmnist"
    datasets = []

    # CMNIST already provides training, validation and test splits
    for split in ["train", "validation", "test"]:
        table = pd.read_csv(root / f"{split}.csv")

        # Discard Russian letters not present in Bulgarian
        table = table[table["Russian"].isin(BG_RUSSIAN_IDS)]

        # Remap the remaining labels to the range 0-29
        labels = table["Russian"].map(BG_RUSSIAN_IDS).tolist()
        paths = [str(root / "allbi" / filename) for filename in table["filename"]]

        # Associate each image path with its character ID
        dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

        dataset = prepare_dataset(
            dataset,
            preprocess_cmnist,
            batch_size,
            training=split == "train",
        )

        datasets.append(dataset)

    train, validation, test = datasets
    return train, validation, test, BG_LETTERS


def load_dataset(language, data_dir="data", batch_size=128):
    if language == "english":
        return load_english(data_dir, batch_size)

    if language == "bulgarian":
        return load_bulgarian(data_dir, batch_size)


def save_labels(path, labels):
    Path(path).write_text(
        json.dumps({"labels": labels}, ensure_ascii=False),
        encoding="utf-8",
    )
