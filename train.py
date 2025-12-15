import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from model import create_cnn_model, create_transfer_learning_model

# Parametry
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 5

# Mapowanie emocji
EMOTION_MAP = {
    'Angry': 0,
    'Fear': 1,
    'Happy': 2,
    'Sad': 3,
    'Surprise': 4
}


def create_data_generators(train_dir, val_dir):
    """
    Tworzy generatory danych z augmentacją dla treningu i walidacji.
    """
    # Generator dla danych treningowych z augmentacją
    train_datagen = ImageDataGenerator(
        rescale=1. / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        shear_range=0.2,
        fill_mode='nearest'
    )

    # Generator dla danych walidacyjnych (tylko normalizacja)
    val_datagen = ImageDataGenerator(rescale=1. / 255)

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        shuffle=False
    )

    return train_generator, val_generator


def plot_training_history(history, save_path='training_history.png'):
    """
    Rysuje wykresy accuracy i loss podczas treningu.
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Accuracy
    axes[0].plot(history.history['accuracy'], label='Train Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)

    # Loss
    axes[1].plot(history.history['loss'], label='Train Loss')
    axes[1].plot(history.history['val_loss'], label='Val Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Zapisano wykresy treningu: {save_path}")


def evaluate_model(model, val_generator, save_path='confusion_matrix.png'):
    """
    Ewaluuje model i tworzy macierz pomyłek.
    """
    # Predykcje
    val_generator.reset()
    predictions = model.predict(val_generator, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_generator.classes

    # Nazwy klas
    class_names = list(val_generator.class_indices.keys())

    # Raport klasyfikacji
    print("\nRaport klasyfikacji:")
    print(classification_report(y_true, y_pred, target_names=class_names))

    # Macierz pomyłek
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Macierz Pomyłek')
    plt.ylabel('Prawdziwa klasa')
    plt.xlabel('Przewidziana klasa')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Zapisano macierz pomyłek: {save_path}")

    return y_true, y_pred


def train_model(use_transfer_learning=False):
    """
    Główna funkcja trenująca model.
    """
    print("=" * 50)
    print("ROZPOCZĘCIE TRENINGU SIECI NEURONOWEJ")
    print("=" * 50)

    # Ścieżki do danych
    train_dir = 'data/train'
    val_dir = 'data/val'

    # Sprawdzenie czy katalogi istnieją
    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print("BŁĄD: Brak katalogów z danymi!")
        print(f"Upewnij się, że istnieją: {train_dir} i {val_dir}")
        return

    # Tworzenie generatorów danych
    print("\n1. Tworzenie generatorów danych...")
    train_gen, val_gen = create_data_generators(train_dir, val_dir)

    print(f"\nLiczba klas: {len(train_gen.class_indices)}")
    print(f"Klasy: {train_gen.class_indices}")
    print(f"Liczba obrazów treningowych: {train_gen.n}")
    print(f"Liczba obrazów walidacyjnych: {val_gen.n}")

    # Tworzenie modelu
    print("\n2. Tworzenie modelu...")
    if use_transfer_learning:
        print("Używam Transfer Learning (MobileNetV2)")
        model = create_transfer_learning_model(
            input_shape=(*IMG_SIZE, 3),
            num_classes=NUM_CLASSES
        )
        model_name = "emotion_model_transfer"
    else:
        print("Używam własnej architektury CNN")
        model = create_cnn_model(
            input_shape=(*IMG_SIZE, 3),
            num_classes=NUM_CLASSES
        )
        model_name = "emotion_model_cnn"

    model.summary()

    # Callbacks
    callbacks = [
        ModelCheckpoint(
            f'{model_name}_best.keras',
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),