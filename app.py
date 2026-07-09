import numpy as np
import streamlit as st
from PIL import Image
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions
from tensorflow.keras.utils import img_to_array

# ---------- PAGE CONFIG (must be first Streamlit command) ----------
st.set_page_config(page_title="AI Image Classifier", page_icon="🖼️", layout="wide")

# ---------- CUSTOM CSS (purple theme) ----------
st.markdown("""
<style>
    /* Gradient purple button */
    .stButton button {
        background: linear-gradient(90deg, #8E2DE2, #4A00E0) !important;
        color: white !important;
        width: 100%;
        border-radius: 12px;
        height: 3em;
        font-size: 18px;
        font-weight: bold;
        border: none !important;
    }
    /* Purple sidebar background */
    section[data-testid="stSidebar"] {
        background-color: #f5f0ff;
    }
</style>
""", unsafe_allow_html=True)

# ---------- LOAD MODEL (once) ----------
@st.cache_resource
def load_model():
    return MobileNetV2(weights="imagenet")

model = load_model()

# ---------- SIDEBAR ----------
with st.sidebar:
    st.header("ℹ️ How to use")
    st.write("1. Upload a photo (JPG or PNG)")
    st.write("2. Click **Classify Image**")
    st.write("3. See what the AI thinks it is!")
    st.divider()
    st.write("🧠 Powered by MobileNetV2, a deep learning model trained on 1.4M images.")
    st.write("Made by **Vrunda Dholariya**")

# ---------- HEADER (gradient banner) ----------
st.markdown("""
<div style="background: linear-gradient(90deg, #8E2DE2 0%, #4A00E0 100%);
            padding: 25px; border-radius: 15px; text-align: center; margin-bottom: 20px;">
    <h1 style="color: white; margin: 0;">🖼️ AI Image Classifier</h1>
    <p style="color: #EDE7F6; margin: 5px 0 0 0;">Upload any photo and let the AI guess what's in it</p>
</div>
""", unsafe_allow_html=True)

# ---------- UPLOAD ----------
uploaded_file = st.file_uploader("📤 Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="Your image", use_container_width=True)

    with col2:
        if st.button("🔍 Classify Image", type="primary"):
            with st.spinner("🤖 Analyzing the image..."):
                img_resized = img.resize((224, 224))
                img_array = img_to_array(img_resized)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = preprocess_input(img_array)

                predictions = model.predict(img_array)
                results = decode_predictions(predictions, top=3)[0]

            # Highlight the top guess in a themed purple card
            top_name = results[0][1].replace('_', ' ')
            top_conf = results[0][2]
            st.markdown(f"""
            <div style="background: #f3e8ff; padding: 18px; border-radius: 12px;
                        border-left: 6px solid #8E2DE2; margin-bottom: 15px;">
                <h3 style="color: #4A00E0; margin: 0;">🎯 It's most likely a {top_name}</h3>
                <p style="color: #555; margin: 5px 0 0 0;">{top_conf:.1%} confident</p>
            </div>
            """, unsafe_allow_html=True)

            st.write("**Other possibilities:**")
            for label_id, name, confidence in results:
                st.write(f"{name.replace('_', ' ')} — {confidence:.1%}")
                st.progress(float(confidence))

            st.balloons()
