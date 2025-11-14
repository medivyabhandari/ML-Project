import streamlit as st
import torch
from torchvision import transforms
from PIL import Image
import timm
import os

# -------------------------------
# Load Model
# -------------------------------
@st.cache_resource
def load_model():
    model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=10)  # Imagenette has 10 classes
    model.load_state_dict(torch.load("best_model.pth", map_location=torch.device("cpu")))
    model.eval()
    return model

# -------------------------------
# Imagenette Classes
# -------------------------------
imagenette_classes = [
    'tench', 'English springer', 'cassette player', 'chain saw', 'church',
    'French horn', 'garbage truck', 'gas pump', 'golf ball', 'parachute'
]

# -------------------------------
# Image Transform
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# -------------------------------
# App UI
# -------------------------------
st.set_page_config(page_title="Imagenette Classifier", layout="centered")
st.title("🧠 Imagenette Image Classifier")
st.write("Upload an image and let the EfficientNet-B0 model predict the class.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Preprocess and predict
    img_tensor = transform(image).unsqueeze(0)  # Add batch dimension

    model = load_model()
    with torch.no_grad():
        outputs = model(img_tensor)
        _, predicted = torch.max(outputs, 1)
        pred_class = imagenette_classes[predicted.item()]

    st.success(f"✅ Prediction: **{pred_class}**")
