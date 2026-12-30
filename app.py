
import streamlit as st
import torch
import base64
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Nepali Sentiment Analysis",
    page_icon="🇳🇵",
    layout="centered"
)

# ----------------------------------
# BACKGROUND IMAGE
# ----------------------------------

def get_base64_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

try:
    bg_image = get_base64_image("nepali_background.png")

    st.markdown(f"""
    <style>
    .stApp {{
        background-image:
            linear-gradient(rgba(255,255,255,0.25),
                            rgba(255,255,255,0.25)),
            url("data:image/png;base64,{bg_image}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """, unsafe_allow_html=True)

except FileNotFoundError:
    st.warning("Background image not found. Please add nepali_background.png.")

# ----------------------------------
# CUSTOM CSS
# ----------------------------------

st.markdown("""
<style>

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

.main-card {
    background: rgba(255,255,255,0.93);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid rgba(180,30,45,0.15);
    box-shadow: 0 5px 25px rgba(0,0,0,0.10);
}

.hero-title {
    color: #A51C30;
    text-align: center;
    font-size: 34px;
    font-weight: 800;
}

.hero-subtitle {
    color: #263B59;
    text-align: center;
    font-size: 17px;
}

.nepali-text {
    text-align: center;
    color: #263B59;
    font-size: 20px;
    font-weight: 600;
}

div.stButton > button {
    background-color: #B21F35;
    color: white;
    border-radius: 10px;
    border: none;
    height: 48px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background-color: #172D50;
    color: white;
}

.footer {
    text-align: center;
    color: #263B59;
    font-size: 13px;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)

# ----------------------------------
# LOAD MODEL
# ----------------------------------

MODEL_ID = "kprativa/nepali-sentiment-xlm-roberta"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()

# ----------------------------------
# APPLICATION HEADER
# ----------------------------------

st.markdown("""
<div class="main-card">

    <div class="hero-title">
        🇳🇵 नेपाली भावना विश्लेषण
    </div>

    <div class="hero-subtitle">
        Nepali Sentiment Analysis
    </div>

    <br>

    <div class="nepali-text">
        नेपाली भाषाका वाक्यहरूको भावना पहिचान गरौँ।
    </div>

    <p style="text-align:center; color:#555;">
        Understand the emotions behind Nepali text using
        Artificial Intelligence and Natural Language Processing.
    </p>

</div>
""", unsafe_allow_html=True)

st.write("")

# ----------------------------------
# USER INPUT
# ----------------------------------

st.subheader("✍️ Enter Your Nepali Text")

sentence = st.text_area(
    "नेपाली वाक्य लेख्नुहोस्:",
    placeholder="उदाहरण: यो चलचित्र निकै राम्रो छ...",
    height=130
)

# ----------------------------------
# SENTIMENT PREDICTION
# ----------------------------------

if st.button("🔍 Analyze Sentiment"):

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
        confidence = scores[predicted] * 100

        st.divider()

        st.subheader("📊 Sentiment Analysis Result")

        if predicted.lower() in ["positive", "label_1"]:
            st.success("😊 Positive Sentiment | सकारात्मक भावना")
        elif predicted.lower() in ["negative", "label_0"]:
            st.error("☹️ Negative Sentiment | नकारात्मक भावना")
        else:
            st.info(f"Predicted Sentiment: {predicted}")

        st.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.subheader("Sentiment Probabilities")

        for label, score in scores.items():
            st.write(f"**{label}** — {score * 100:.2f}%")
            st.progress(float(score))

    else:
        st.warning("Please enter a Nepali sentence first.")

# ----------------------------------
# FOOTER
# ----------------------------------

st.markdown("""
<div class="footer">
    🇳🇵 Built for Nepali Language Understanding
    <br><br>
    Powered by Fine-tuned XLM-RoBERTa |
    Natural Language Processing
</div>
""", unsafe_allow_html=True)
