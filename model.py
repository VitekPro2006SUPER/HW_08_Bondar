from tensorflow import keras
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions,
)
from PIL import Image
import numpy as np

MODEL_NAME = "MobileNetV2"
IMG_SIZE = (224, 224)


def load_model():
    # Попередньо навчена модель на ImageNet (1000 класів)
    return MobileNetV2(weights="imagenet")


def prepare_image(image: Image.Image):
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    array = keras.utils.img_to_array(image)
    array = np.expand_dims(array, axis=0)  # (1, 224, 224, 3)
    return preprocess_input(array)


def predict(model, image: Image.Image, top: int = 3):
    processed = prepare_image(image)
    preds = model.predict(processed, verbose=0)
    return decode_predictions(preds, top=top)[0]