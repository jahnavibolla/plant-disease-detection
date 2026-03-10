import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("model.h5")

# Class names (PlantVillage dataset classes)
class_names = [
"Apple___Apple_scab","Apple___Black_rot","Apple___Cedar_apple_rust","Apple___healthy",
"Blueberry___healthy",
"Cherry___Powdery_mildew","Cherry___healthy",
"Corn___Cercospora_leaf_spot Gray_leaf_spot","Corn___Common_rust","Corn___Northern_Leaf_Blight","Corn___healthy",
"Grape___Black_rot","Grape___Esca_(Black_Measles)","Grape___Leaf_blight","Grape___healthy",
"Orange___Haunglongbing",
"Peach___Bacterial_spot","Peach___healthy",
"Pepper_bell___Bacterial_spot","Pepper_bell___healthy",
"Potato___Early_blight","Potato___Late_blight","Potato___healthy",
"Raspberry___healthy",
"Soybean___healthy",
"Squash___Powdery_mildew",
"Strawberry___Leaf_scorch","Strawberry___healthy",
"Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___Late_blight","Tomato___Leaf_Mold",
"Tomato___Septoria_leaf_spot","Tomato___Spider_mites","Tomato___Target_Spot",
"Tomato___Yellow_Leaf_Curl_Virus","Tomato___mosaic_virus","Tomato___healthy"
]

# Title
st.title("🌿 Plant Disease Detection System")

# Upload image
uploaded_file = st.file_uploader("Upload a Leaf Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:

    # Open image
    img = Image.open(uploaded_file)

    # Resize image
    img = img.resize((128,128))

    # Show uploaded image
    st.image(img, caption="Uploaded Leaf Image", width=300)

    # Convert image to array
    img_array = np.array(img)

    # Normalize
    img_array = img_array / 255.0

    # Expand dimensions
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    prediction = model.predict(img_array)

    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction)

    # Show results
    st.success(f"Predicted Disease: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}")