import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.utils import load_img, img_to_array

# Load the pretrained model
model=MobileNetV2(weights="imagenet")

# 1. Load your image and resize it to 224x224 pixels (the size MobileNetV2 expects)
img=load_img("test.jpg", target_size=(224,224))

# 2. Convert image into numbers (a grid of pixels)
img_array=img_to_array(img)

# 3. Add a batch dimension ( the model expects a group of images, even if it is one)
img_array=np.expand_dims(img_array,axis=0)

# 4. Scale the pixel values the same way the model was trained
img_array=preprocess_input(img_array)

# 5. Ask the model to predict
predictions=model.predict(img_array)

# 6. Turn the prediction numbers into  readable labels (top 3 guesses)
results=decode_predictions(predictions, top=3)[0]

print("Top Predictions")
for label_id, name, confidence in results:
    print(f" {name}: {confidence:.1%}")