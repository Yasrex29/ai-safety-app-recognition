# 🛡️ AI Safety & Deepfake Detection App

This project is an AI-powered web application that detects:

- 🛡️ Cyberbullying / Toxic Text
- 🎭 Deepfake Images

Built using:
- Streamlit
- Hugging Face Transformers
- PyTorch

## 🚀 Features

### 1️⃣ Cyberbullying Detection
Uses a pretrained toxic BERT model to classify text as:
- Toxic
- Non-toxic

### 2️⃣ Deepfake Image Detection
Template-based CNN model using ResNet18.

## ▶️ Run Locally

Install dependencies:

pip install -r requirements.txt

Run app:

streamlit run app.py

## 🌐 Deploy

Recommended:
- Streamlit Community Cloud
- Render

---

⚠️ Note:
Deepfake detection uses a template model. For production, train on a dataset like FaceForensics++.
