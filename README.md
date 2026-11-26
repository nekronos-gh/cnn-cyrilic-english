# Handwritten Latin and Bulgarian Letter Recognition

This project trains two convolutional neural networks to classify handwritten English and Bulgarian letters.

## Setup and execution

Python 3.13 is required for the TensorFlow CPU wheel used here.
The drawing app also requires the DejaVu Sans font (`DejaVuSans.ttf`), used to
render English and Cyrillic text. On Debian or Ubuntu, install it with:

```bash
sudo apt install fonts-dejavu-core
```

On other systems, install the equivalent DejaVu Sans font package and ensure
`DejaVuSans.ttf` is available to Pillow.

```bash
pip install -r requirements.txt
make all EPOCHS=5 BATCH_SIZE=128
make run
```

After setup, the code can be executed without make as:

```bash
python src/train.py --language english --epochs 5
python src/train.py --language bulgarian --epochs 5
python src/train.py --language all --epochs 5
python src/evaluate.py --language all
python src/draw.py
```

### Datasets

EMNIST's official train set is partitioned into 90% training and 10% validation; its official test split is kept intact. Source labels 1–26 are checked and mapped to contiguous zero-based `A`–`Z` classes (the case variants are already merged in the letters task).

CMNIST uses the official `train.csv`, `validation.csv`, and `test.csv` files and only the `allbi/` image variant. Its `Russian` label column is mapped from the 33 Cyrillic source IDs to the Bulgarian 30-letter alphabet; non-Cyrillic rows and the Russian-only `Ё`, `Ы`, and `Э` classes are excluded.

Images are single-channel, 28×28, normalized to `[0, 1]`, with white strokes on black. EMNIST glyphs are transposed into upright orientation. CMNIST's binary images are inverted. Both use a foreground crop, aspect-ratio-preserving fit to a 20×20 region, and centering on a 28×28 canvas.
