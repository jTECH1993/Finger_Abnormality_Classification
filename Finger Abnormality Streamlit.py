import streamlit as st
import numpy as np
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt

from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.applications.efficientnet import EfficientNetB4, preprocess_input

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="Finger X-ray Abnormality Detection",
    page_icon="🦴",
    layout="centered"
)

st.title("🦴 Finger X-ray Abnormality Detection System")
st.write("EfficientNetB4 Deep Learning Model")

# =====================================================
# PATH
# =====================================================

MODEL_PATH = r"F:\Finger Abnormality classification\Processed Dataset\EfficientNetB4_Finger.weights.h5"

IMG_SIZE = 380

# =====================================================
# BUILD MODEL (SAME AS TRAINING)
# =====================================================

def build_model():

    base_model = EfficientNetB4(
        weights=None,
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )

    x = GlobalAveragePooling2D()(base_model.output)
    x = BatchNormalization()(x)

    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)

    x = Dense(128, activation="relu")(x)
    x = Dropout(0.2)(x)

    feature_layer = Dense(
        64,
        activation="relu",
        name="feature_layer"
    )(x)

    output = Dense(1, activation="sigmoid")(feature_layer)

    model = Model(base_model.input, output)

    model.load_weights(MODEL_PATH)

    return model


model = build_model()

# =====================================================
# IMAGE PREPROCESS
# =====================================================

def preprocess_image(img):

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32)

    img = preprocess_input(img)

    img = np.expand_dims(img, axis=0)

    return img

# =====================================================
# GRAD-CAM
# =====================================================

def find_last_conv(model):

    for layer in reversed(model.layers):

        if isinstance(layer, (tf.keras.layers.Conv2D,
                              tf.keras.layers.DepthwiseConv2D)):
            return layer.name


def gradcam(img_tensor):

    last_conv = find_last_conv(model)

    grad_model = Model(
        model.inputs,
        [model.get_layer(last_conv).output, model.output]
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
# FILE UPLOAD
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

    # -------------------------------------------------

    img_tensor = preprocess_image(img)

    pred = model.predict(img_tensor)[0][0]

    st.subheader("Prediction")

    if pred > 0.5:

        st.error(f"⚠ Abnormal Finger Detected (Confidence {pred:.2f})")

    else:

        st.success(f"✅ Normal Finger (Confidence {1-pred:.2f})")

    # -------------------------------------------------
    # GRAD CAM
    # -------------------------------------------------

    heatmap = gradcam(img_tensor)

    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))

    heatmap = plt.cm.jet(heatmap)[...,:3]

    overlay = 0.6*(img/255.0) + 0.4*heatmap

    overlay = np.clip(overlay,0,1)

    st.subheader("Model Attention (Grad-CAM)")

    st.image(overlay, use_column_width=True)