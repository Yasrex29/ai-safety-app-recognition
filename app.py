import streamlit as st
import torch
import torch.nn as nn
from transformers import pipeline
from torchvision import models, transforms
from PIL import Image

st.set_page_config(page_title="AI Safety App", layout="centered")

st.title("🛡️ AI Safety & Deepfake Detection App")

option = st.sidebar.selectbox(
    "Choose Tool",
    ["Cyberbullying Detection", "Deepfake Image Detection"]
)

# -----------------------------
# CYBERBULLYING DETECTION
# -----------------------------
if option == "Cyberbullying Detection":

    st.header("🛡️ Cyberbullying Detector")

    text_input = st.text_area("Enter text to analyze:")

    if st.button("Analyze Text"):

        if text_input.strip() == "":
            st.warning("Please enter some text.")
        else:
            with st.spinner("Analyzing..."):
                classifier = pipeline(
                    "text-classification",
                    model="unitary/toxic-bert"
                )
                result = classifier(text_input)[0]

            label = result["label"]
            score = result["score"]

            st.subheader("Result:")

            if score > 0.7:
                st.error(f"🚨 FLAGGED: {label} (Confidence: {score:.2f})")
            else:
                st.success(f"✅ SAFE: {label} (Confidence: {score:.2f})")

# -----------------------------
# DEEPFAKE DETECTION
# -----------------------------
elif option == "Deepfake Image Detection":

    st.header("🎭 Deepfake Image Detector")

    uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:

        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        if st.button("Analyze Image"):

            with st.spinner("Analyzing image..."):

                model = models.resnet18(pretrained=True)
                model.fc = nn.Linear(model.fc.in_features, 2)
                model.eval()

                transform = transforms.Compose([
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                ])

                img_tensor = transform(image).unsqueeze(0)

                with torch.no_grad():
                    outputs = model(img_tensor)
                    _, predicted = torch.max(outputs, 1)

                classes = ["Real", "Fake"]
                prediction = classes[predicted.item()]

            st.subheader("Result:")

            if prediction == "Fake":
                st.error("🚨 Likely Deepfake")
            else:
                st.success("✅ Likely Real")

st.markdown("---")
st.caption("Built with Streamlit + HuggingFace + PyTorch")
