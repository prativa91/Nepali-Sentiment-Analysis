
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Hugging Face model repository

MODEL_ID = "kprativa/nepali-sentiment-xlm-roberta"

# Load model and tokenizer
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# Page configuration
st.set_page_config(
    page_title="Nepali Sentiment Analysis",
    page_icon="🇳🇵",
    layout="centered"
)

st.title("🇳🇵 Nepali Sentiment Analysis")
st.write("Analyze the sentiment of Nepali text using fine-tuned XLM-RoBERTa.")

# User input
sentence = st.text_area(
    "Enter a Nepali sentence:",
    placeholder="यहाँ नेपाली वाक्य लेख्नुहोस्..."
)

if st.button("Analyze Sentiment"):
    if sentence.strip():
        inputs = tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=1)[0]

        scores = {
            model.config.id2label[i]: probabilities[i].item()
            for i in range(len(probabilities))
        }

        predicted = max(scores, key=scores.get)

        st.subheader(f"Prediction: {predicted}")
        st.write(f"Confidence: {scores[predicted] * 100:.2f}%")

        st.write("### Sentiment probabilities")
        for label, score in scores.items():
            st.write(f"{label}: {score * 100:.2f}%")
            st.progress(float(score))
    else:
        st.warning("Please enter a Nepali sentence.")
