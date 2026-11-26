import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont

from datasets import center_scale

CANVAS_SIZE = 400
WINDOW = "Character recognition"


def load_model(model_dir, language):
    model = tf.keras.models.load_model(model_dir / f"{language}.keras")

    labels = json.loads(
        (model_dir / f"{language}_labels.json").read_text(encoding="utf-8")
    )["labels"]

    return model, labels


def predict(canvas, model, labels):
    # Normalize pixels and add the grayscale channel
    image = tf.convert_to_tensor(canvas, dtype=tf.float32) / 255.0
    image = center_scale(image[..., None])

    # Add the batch dimension and perform inference
    probabilities = model(image[None, ...], training=False).numpy()[0]

    # Select the most probable character
    index = np.argmax(probabilities)

    return f"{labels[index]} ({probabilities[index]:.1%})"


def run(model_dir):
    models = {
        language: load_model(model_dir, language)
        for language in ["english", "bulgarian"]
    }

    canvas = np.zeros((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8)

    language = "english"
    prediction = ""
    last_point = None

    # Pillow supports Cyrillic characters, unlike cv2.putText()
    font = ImageFont.truetype("DejaVuSans.ttf", 20)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    def mouse(event, x, y, flags, param):
        nonlocal last_point, prediction

        # Account for the header above the drawing canvas
        y -= 80

        if event == cv2.EVENT_LBUTTONDOWN:
            if 0 <= x < CANVAS_SIZE and 0 <= y < CANVAS_SIZE:
                last_point = (x, y)
                cv2.circle(canvas, last_point, 8, 255, -1)

        elif event == cv2.EVENT_MOUSEMOVE and last_point is not None:
            # Connect consecutive mouse positions to draw continuous strokes
            cv2.line(canvas, last_point, (x, y), 255, 16)
            last_point = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            # Classify the character after each completed stroke
            if last_point is not None:
                model, labels = models[language]
                prediction = predict(canvas, model, labels)

            last_point = None

    cv2.setMouseCallback(WINDOW, mouse)

    try:
        while True:
            # Create a frame containing a header and the drawing canvas
            frame = np.zeros((480, 400), dtype=np.uint8)
            frame[80:, :] = canvas

            # Render text using Pillow for Unicode support
            display = Image.fromarray(frame)
            draw = ImageDraw.Draw(display)

            draw.text(
                (10, 5),
                f"{language.capitalize()} | 1: EN  2: BG",
                font=font,
                fill=255,
            )
            draw.text(
                (10, 30),
                f"Prediction: {prediction}",
                font=font,
                fill=255,
            )
            draw.text(
                (10, 55),
                "C: Clear | Q: Quit",
                font=font,
                fill=255,
            )

            cv2.imshow(WINDOW, np.array(display))
            key = cv2.waitKey(20) & 0xFF

            if key in (ord("q"), 27):
                break

            if key in (ord("1"), ord("2")):
                language = "english" if key == ord("1") else "bulgarian"

            # Clear the canvas when requested or when switching language
            if key in (ord("c"), ord("1"), ord("2")):
                canvas.fill(0)
                prediction = ""
                last_point = None

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models")
    args = parser.parse_args()

    run(Path(args.model_dir))
