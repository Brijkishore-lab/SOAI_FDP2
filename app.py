from pathlib import Path
import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Fruit Image Classifier",
    page_icon="🍎",
    layout="centered"
)

MODEL_PATH = Path("models/fruit_cnn.keras")
CLASS_PATH = Path("models/class_names.json")
IMAGE_SIZE = (128, 128)

st.title("🍎 Fruit Image Classification Using CNN")
st.write(
    "Upload an image of an **Apple, Banana, or Orange**. "
    "The trained CNN model will predict the fruit category."
)

@st.cache_resource
def load_model_and_classes():
    model = tf.keras.models.load_model(MODEL_PATH)
    with open(CLASS_PATH, encoding="utf-8") as f:
        class_names = json.load(f)
    return model, class_names

if not MODEL_PATH.exists() or not CLASS_PATH.exists():
    st.error(
        "Trained model files were not found. First run `python prepare_data.py` "
        "and `python train.py` from the project folder."
    )
    st.stop()

try:
    model, class_names = load_model_and_classes()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

uploaded_file = st.file_uploader(
    "Choose a fruit image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded image", use_container_width=True)

        resized = image.resize(IMAGE_SIZE)
        image_array = np.asarray(resized, dtype=np.float32)
        image_batch = np.expand_dims(image_array, axis=0)

        if st.button("Classify Fruit", type="primary", use_container_width=True):
            with st.spinner("Analyzing image..."):
                probabilities = model.predict(image_batch, verbose=0)[0]

            predicted_index = int(np.argmax(probabilities))
            predicted_class = class_names[predicted_index]
            confidence = float(probabilities[predicted_index]) * 100

            st.success(f"Prediction: **{predicted_class}**")
            st.metric("Model confidence", f"{confidence:.2f}%")
            st.subheader("Class probabilities")
            probability_data = {
                class_names[i]: float(probabilities[i]) for i in range(len(class_names))
            }
            st.bar_chart(probability_data)

            st.caption(
                "Confidence is the model's softmax score, not a guarantee of correctness. "
                "Results depend on the training data and image quality."
            )
    except Exception as exc:
        st.error(f"Unable to process this image: {exc}")

st.divider()
st.subheader("About this project")
st.write(
    "This application uses a Convolutional Neural Network (CNN) built with "
    "TensorFlow/Keras. The model learns image features during training and "
    "uses a Softmax output layer to estimate the three fruit classes."
)
st.caption("Educational demonstration project.")
