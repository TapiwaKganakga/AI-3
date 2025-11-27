
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

st.title('MNIST Digit Classifier')

@st.cache_resource
def load_model():
    return tf.keras.models.load_model('models/mnist_cnn.h5')

model = load_model()

upload = st.file_uploader("Upload digit image", type=["png","jpg","jpeg"])
if upload:
    img = Image.open(upload).convert("L")
    img = ImageOps.invert(img.resize((28,28)))
    arr = np.array(img).astype("float32")/255.0
    arr = arr.reshape(1,28,28,1)
    pred = model.predict(arr)
    st.write("Prediction:", np.argmax(pred))
