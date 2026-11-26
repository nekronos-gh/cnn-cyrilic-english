from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D


def build_model(num_classes):
    model = Sequential(
        [
            # Grayscale input image
            Input(shape=(28, 28, 1)),
            # Extract basic features such as edges and strokes
            Conv2D(32, 3, activation="relu"),
            MaxPooling2D(2),
            # Extract more complex combinations of features
            Conv2D(64, 3, activation="relu"),
            MaxPooling2D(2),
            # Learn combinations of features for classification
            Flatten(),
            Dense(128, activation="relu"),
            # Reduce overfitting during training
            Dropout(0.25),
            # Output a probability for each character
            Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model
