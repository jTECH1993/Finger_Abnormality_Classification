import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
import gdown
import os

from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.applications.efficientnet import EfficientNetB4, preprocess_input

# =====================================================
# CONFIG
# =====================================================

IMG_SIZE = 380
MODEL_PATH = "model.h5"

# =====================================================
# DOWNLOAD MODEL FROM GOOGLE DRIVE
# =====================================================

if not os.path.exists(MODEL_PATH):
    st.info("Downloading model... please wait ⏳")
    url = "https://drive.google.com/uc?id=1nNDOeNqNqYuLdeGJ6N8enixLhmG0zqk4"
    gdown.download(url, MODEL_PATH, quiet=False)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Finger X-ray Detection",
    page_icon="🦴",
    layout="centered"
)

st.title("🦴 Finger X-ray Abnormality Detection System")
st.write("EfficientNetB4 Deep Learning Model")

# =====================================================
# BUILD MODEL
# =====================================================

@st.cache_resource
def load_model():

    base_model = EfficientNetB4(
        weights="imagenet",
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = GlobalAveragePooling2D()(base_model.output)
    x = BatchNormalization()(x)

    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)

    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)

    feature_layer = Dense(64, activation="relu", name="feature_layer")(x)
    output = Dense(1, activation="sigmoid")(feature_layer)

    model = Model(base_model.input, output)

    # 🔥 IMPORTANT: load weights from downloaded file
    model.load_weights(MODEL_PATH)

    # warmup
    model.predict(np.zeros((1, IMG_SIZE, IMG_SIZE, 3)))

    return model


model = load_model()
st.success("✅ Model Loaded Successfully")

# =====================================================
# PREPROCESS
# =====================================================

def preprocess_image(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32)
    img = preprocess_input(img)
    return np.expand_dims(img, axis=0)

# =====================================================
# GRAD-CAM
# =====================================================

def find_last_conv(model):
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D,
                              tf.keras.layers.DepthwiseConv2D)):
            return layer.name

LAST_CONV = find_last_conv(model)

def gradcam(img_tensor):

    grad_model = Model(
        model.inputs,
        [model.get_layer(LAST_CONV).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.nn.relu(heatmap)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()

# =====================================================
# UI
# =====================================================

uploaded_file = st.file_uploader(
    "Upload Finger X-ray",
    type=["png","jpg","jpeg"]
)

if uploaded_file:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    st.image(img, caption="Uploaded X-ray", use_column_width=True)

    img_tensor = preprocess_image(img)
    pred = model.predict(img_tensor, verbose=0)[0][0]

    st.subheader("Prediction")

    if pred > 0.5:
        st.error(f"⚠ Abnormal Finger Detected (Confidence {pred:.2f})")
    else:
        st.success(f"✅ Normal Finger (Confidence {1-pred:.2f})")

    st.subheader("Model Attention (Grad-CAM)")

    heatmap = gradcam(img_tensor)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = plt.cm.jet(heatmap)[...,:3]

    overlay = 0.6*(img/255.0) + 0.4*heatmap
    overlay = np.clip(overlay,0,1)

    st.image(overlay, use_column_width=True)
