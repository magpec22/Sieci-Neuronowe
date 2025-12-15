import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras.preprocessing import image
import os

# Mapowanie emocji
EMOTIONS = ['Angry', 'Fear', 'Happy', 'Sad', 'Surprise']


def predict_emotion(model_path, img_path, img_size=(224, 224)):
    """
    Przewiduje emocję dla pojedynczego obrazu.
    """
    # Wczytanie modelu
    model = keras.models.load_model(model_path)

    # Wczytanie i przygotowanie obrazu
    img = image.load_img(img_path, target_size=img_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array /= 255.0

    # Predykcja
    predictions = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]

    # Wyświetlenie
    plt.figure(figsize=(10, 5))

    # Obraz
    plt.subplot(1, 2, 1)
    plt.imshow(img)
    plt.title(f'Przewidziana emocja: {EMOTIONS[predicted_class]}\nPewność: {confidence:.2%}')
    plt.axis('off')

    # Wykres prawdopodobieństw
    plt.subplot(1, 2, 2)
    plt.barh(EMOTIONS, predictions[0])
    plt.xlabel('Prawdopodobieństwo')
    plt.title('Rozkład prawdopodobieństw')
    plt.xlim([0, 1])

    plt.tight_layout()
    plt.savefig('prediction_result.png', dpi=300, bbox_inches='tight')
    plt.show()

    return EMOTIONS[predicted_class], confidence


if __name__ == "__main__":
    model_path = 'emotion_model_cnn_best.keras'  # Lub emotion_model_transfer_best.keras
    img_path = input("Podaj ścieżkę do obrazu: ")

    if os.path.exists(img_path):
        emotion, conf = predict_emotion(model_path, img_path)
        print(f"\nWynik: {emotion} ({conf:.2%})")
    else:
        print("Plik nie istnieje!")
