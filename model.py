import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def create_cnn_model(input_shape=(224, 224, 3), num_classes=5):
    """
    Tworzy model CNN do klasyfikacji emocji.

    Args:
        input_shape: wymiary obrazu (wysokość, szerokość, kanały)
        num_classes: liczba klas emocji (5)

    Returns:
        model: skompilowany model keras
    """
    model = keras.Sequential([
        # Warstwa wejściowa
        layers.Input(shape=input_shape),

        # Blok konwolucyjny 1
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Blok konwolucyjny 2
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Blok konwolucyjny 3
        layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Blok konwolucyjny 4
        layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        # Spłaszczenie i warstwy fully-connected
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),

        # Warstwa wyjściowa
        layers.Dense(num_classes, activation='softmax')
    ])

    # Kompilacja modelu
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


def create_transfer_learning_model(input_shape=(224, 224, 3), num_classes=5):
    """
    Alternatywny model z transfer learning (MobileNetV2).
    Często daje lepsze wyniki niż model od zera.
    """
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )

    # Zamrożenie warstw bazowych
    base_model.trainable = False

    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


if __name__ == "__main__":
    # Test modelu
    model = create_cnn_model()
    model.summary()

    print("\n" + "=" * 50)
    print("Model z Transfer Learning:")
    print("=" * 50 + "\n")

    model_tl = create_transfer_learning_model()
    model_tl.summary()