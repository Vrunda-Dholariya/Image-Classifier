import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2

print("Tensor Flow version:", tf.__version__)

# Load the pre-trained model(downloads the weights first time)
model=MobileNetV2(weights="imagenet")

print("Model loaded!")