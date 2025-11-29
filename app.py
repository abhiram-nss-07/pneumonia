import streamlit as st
import numpy as np
from PIL import Image

try:
    import tf_keras
    import tensorflow as tf 
except ImportError:
    st.error("Missing library! Please run: pip install tf-keras")
    st.stop()

# Define image size 
img_size = 224

# Setup the app title
st.title("🩺 Pneumonia Detection from Chest X-Ray")
st.write("Upload a chest X-ray and I will predict if it is Normal or Pneumonia.")

# Load the model
@st.cache_resource
def load_my_model():
    try:
        return tf_keras.models.load_model("pneumonia_model.h5")
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

model = load_my_model()

file = st.file_uploader("Upload X-ray Image", type=["jpg", "jpeg", "png"])

def process(img):
    # Resize image to match model input
    img = img.resize((img_size, img_size))
    # Convert to numpy array and normalize
    img = np.array(img) / 255.0
    # Add batch dimension (1, 224, 224, 3)
    return np.expand_dims(img, axis=0)

if file:
    # Display the uploaded image
    img = Image.open(file).convert('RGB') 
    st.image(img, width=300, caption="Uploaded X-Ray")

    if st.button("Predict"):
        if model is None:
            st.error("Model failed to load. Check file path.")
        else:
            with st.spinner('Analyzing...'):
                x = process(img)
                
                # Predict
                try:
                    pred = model.predict(x, verbose=0)[0][0]
                    
                    # Display results
                    st.write(f"Confidence Score: {pred:.4f}")
                    
                    if pred > 0.5:
                        st.error(f"❗ Pneumonia Detected (Confidence: {pred*100:.2f}%)")
                    else:
                        st.success(f"✔ Normal Chest X-Ray (Confidence: {(1-pred)*100:.2f}%)")
                        
                except Exception as e:
                    st.error(f"Error during prediction: {e}")