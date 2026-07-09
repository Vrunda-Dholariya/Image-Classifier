# 🖼️ AI Image Classifier

A live deep-learning web app that identifies the object in any uploaded photo,
using a pre-trained convolutional neural network (MobileNetV2) with transfer
learning. Built with TensorFlow/Keras and Streamlit.

**🔗 Live Demo:** _(paste your Streamlit link here after deploying)_

---

## 📌 What it does
Upload any photo and the app predicts what's in it — returning the top 3 guesses
with confidence scores.

## 🧠 Machine Learning concept
This project uses **transfer learning** — instead of training a model from
scratch, it reuses **MobileNetV2**, a Convolutional Neural Network (CNN) that
Google already trained on 1.4 million images (ImageNet, 1,000 object classes).

## 🛠️ Tech Stack
- **Python**
- **TensorFlow / Keras** — the deep learning model (MobileNetV2)
- **Pillow (PIL)** — image loading and processing
- **NumPy** — array handling
- **Streamlit** — web interface and deployment

## ⚙️ How it works (the computer vision pipeline)
1. User uploads an image.
2. The image is resized to 224x224 and converted to a pixel array.
3. A batch dimension is added and pixels are normalized (`preprocess_input`).
4. MobileNetV2 predicts probabilities across 1,000 object classes.
5. `decode_predictions` returns the top 3 human-readable labels with confidence.

## ▶️ Run it locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

---
Built by **Vrunda Dholariya** as part of my AI/ML learning journey. 🚀
