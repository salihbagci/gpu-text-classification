import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# 1. Page config

st.set_page_config(
    page_title="IMDb Sentiment Classifier",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 IMDb Sentiment Classifier")
st.write("Enter an English movie review or sentence, and the model will predict whether it is positive or negative.")


# 2. Device setup

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 3. Load saved model/tokenizer

MODEL_PATH = "saved_model"

@st.cache_resource
def load_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(device)
    model.eval()
    return tokenizer, model

try:
    tokenizer, model = load_model_and_tokenizer()
except OSError:
    st.error('Run python train.py to create saved_model before launching inference.')
    st.stop()

label_map = {
    0: "negative",
    1: "positive"
}


# 4. Prediction function

def predict_text(text: str):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=128
    )

    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        logits = outputs.logits
        prediction_id = torch.argmax(logits, dim=1).item()

        probabilities = torch.softmax(logits, dim=1)[0]
        confidence = probabilities[prediction_id].item()

    return label_map[prediction_id], confidence


# 5. UI

user_input = st.text_area(
    "Enter your text:",
    height=150,
    placeholder="Example: This movie was fantastic and I loved every second of it."
)

if st.button("Predict Sentiment"):
    if user_input.strip() == "":
        st.warning("Please enter a sentence first.")
    else:
        prediction, confidence = predict_text(user_input)

        if prediction == "positive":
            st.success(f"Prediction: {prediction}")
        else:
            st.error(f"Prediction: {prediction}")

        st.write(f"Confidence: {confidence:.4f}")