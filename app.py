import os
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf

MODEL_PATH = "mnist_cnn.keras"

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="✍️",
    layout="centered"
)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image(image):
    # Convert image to grayscale
    image = image.convert("L")

    arr = np.array(image)

    # Convert to MNIST style:
    # white digit on black background
    if arr.mean() > 127:
        image = ImageOps.invert(image)

    # Remove small noise
    image = image.point(lambda p: 255 if p > 40 else 0)

    # Find digit area
    bbox = image.getbbox()

    if bbox:
        image = image.crop(bbox)

    # Resize while keeping aspect ratio
    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Create 28x28 black canvas
    canvas = Image.new("L", (28, 28), 0)

    # Center digit
    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    # Normalize
    arr = np.array(canvas).astype("float32") / 255.0

    # Add batch and channel dimensions
    arr = np.expand_dims(arr, axis=(0, -1))

    return canvas, arr


# -----------------------------
# Streamlit UI
# -----------------------------

st.title("✍️ Handwritten Digit Recognition")

st.write(
    "Upload an image containing one handwritten digit (0–9). "
    "A CNN trained on the MNIST dataset will predict the digit."
)

# Check model
if not os.path.exists(MODEL_PATH):

    st.error(
        "Model file 'mnist_cnn.keras' was not found. "
        "Please train your model in Jupyter Notebook and save it as "
        "'mnist_cnn.keras'."
    )

    st.stop()


# Load model
model = load_model()


# Upload image
uploaded_file = st.file_uploader(
    "Upload a handwritten digit image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    # Open uploaded image
    image = Image.open(uploaded_file)

    st.subheader("Uploaded Image")

    st.image(
        image,
        width=250
    )

    # Preprocess
    processed_image, input_data = preprocess_image(image)

    st.subheader("Processed 28 × 28 Image")

    st.image(
        processed_image,
        width=180
    )

    # Prediction
    probabilities = model.predict(
        input_data,
        verbose=0
    )[0]

    prediction = int(
        np.argmax(probabilities)
    )

    confidence = float(
        probabilities[prediction]
    )

    # Result
    st.success(
        f"Predicted Digit: {prediction}"
    )

    st.metric(
        "Confidence",
        f"{confidence:.2%}"
    )

    # Probability distribution
    st.subheader("Prediction Probabilities")

    for digit, probability in enumerate(probabilities):

        st.write(
            f"**{digit}** — {probability:.2%}"
        )

        st.progress(
            float(probability)
        )


st.markdown("---")

st.caption(
    "CodeAlpha Internship — Task 3: Handwritten Character Recognition"
)