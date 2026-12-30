
import streamlit as st
import torch
import base64
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Nepali Sentiment Analysis",
    page_icon="🇳🇵",
    layout="centered"
)

# ==========================================
# 2. BACKGROUND IMAGE
# ==========================================

def get_base64_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

try:
    bg_image = get_base64_image("nepali_background.png")

    st.markdown(f"""
    <style>
    .stApp {{
        background-image:
            linear-gradient(
                rgba(255, 255, 255, 0.35),
                rgba(255, 255, 255, 0.35)
            ),
            url("data:image/png;base64,{bg_image}");

        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """, unsafe_allow_html=True)

except FileNotFoundError:
    pass

# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

/* Main page width */
.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Header card */
.main-card {
    background: rgba(255, 255, 255, 0.94);
    padding: 30px 25px;
    border-radius: 18px;
    border: 1px solid rgba(165, 28, 48, 0.2);
    box-shadow: 0 5px 25px rgba(0, 0, 0, 0.12);
    margin-bottom: 25px;
}

/* Main Nepali title */
.hero-title {
    color: #A51C30 !important;
    text-align: center;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 8px;
}

/* English subtitle */
.hero-subtitle {
    color: #263B59 !important;
    text-align: center;
    font-size: 21px;
    font-weight: 700;
}

/* Nepali description */
.nepali-text {
    text-align: center;
    color: #263B59 !important;
    font-size: 19px;
    font-weight: 600;
    margin-top: 22px;
}

/* English description */
.description {
    text-align: center;
    color: #444444 !important;
    font-size: 15px;
    line-height: 1.7;
}

/* Input heading */
.input-heading {
    color: #A51C30 !important;
    font-size: 23px !important;
    font-weight: 800 !important;
    margin-top: 25px;
    margin-bottom: 12px;
}

/* Text area label */
.stTextArea label,
.stTextArea label p {
    color: #263B59 !important;
    font-weight: 700 !important;
    font-size: 16px !important;
}

/* Text area */
.stTextArea textarea {
    background-color: rgba(255, 255, 255, 0.96) !important;
    color: #202020 !important;
    border: 1.5px solid #A51C30 !important;
    border-radius: 12px !important;
    font-size: 16px !important;
}

/* Sample review buttons */
div.stButton > button {
    background-color: rgba(255, 255, 255, 0.94);
    color: #263B59 !important;
    border: 1px solid #D5CACA !important;
    border-radius: 10px !important;
    min-height: 55px;
    width: 100%;
    font-size: 14px;
    font-weight: 600;
    padding: 10px;
}

/* Sample button hover */
div.stButton > button:hover {
    border: 1.5px solid #A51C30 !important;
    background-color: #FCEDEF !important;
    color: #A51C30 !important;
}

/* Analyze button */
div.stButton > button[kind="primary"] {
    background-color: #A51C30 !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    min-height: 48px;
    font-size: 16px;
    font-weight: 700;
}

/* Section headings */
h2, h3 {
    color: #263B59 !important;
}

/* Footer */
.footer {
    text-align: center;
    color: #263B59 !important;
    font-size: 13px;
    padding-top: 30px;
    padding-bottom: 10px;
    font-weight: 500;
}

/* Result metric */
[data-testid="stMetric"] {
    background: rgba(255, 255, 255, 0.94);
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #E5D5D5;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# 4. LOAD FINE-TUNED MODEL
# ==========================================

MODEL_ID = "kprativa/nepali-sentiment-xlm-roberta"

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID)
    model.eval()
    return tokenizer, model

try:
    tokenizer, model = load_model()

except Exception as e:
    st.error("Unable to load the sentiment analysis model.")
    st.exception(e)
    st.stop()

# ==========================================
# 5. APPLICATION HEADER
# ==========================================

st.markdown(
    """
    <h1 class="hero-title">
        <span style="font-size:24px;">🇳🇵</span>
        नेपाली भावना विश्लेषण
    </h1>

    <h3 class="hero-subtitle">
        Nepali Sentiment Analysis
    </h3>

    <p class="nepali-text">
        नेपाली भाषाका वाक्यहरूको भावना पहिचान गरौँ।
    </p>

    <p class="description">
        Understand the emotions behind Nepali text using
        Artificial Intelligence and Natural Language Processing.
    </p>
    """,
    unsafe_allow_html=True
)

# ==========================================
# 6. SAMPLE REVIEWS
# ==========================================

st.subheader("💡 Try Sample Reviews")

st.write(
    "Select any sample review below to automatically "
    "fill the text box and test the model."
)

positive_reviews = [
    "यो रेस्टुरेन्टको खाना निकै मिठो थियो।",
    "कर्मचारीहरूको व्यवहार एकदमै राम्रो थियो।",
    "रेस्टुरेन्टको वातावरण सफा र शान्त थियो।",
    "खानाको मूल्य उचित थियो र सेवा उत्कृष्ट थियो।",
    "यहाँको खाना स्वादिष्ट र ताजा थियो।"
]

negative_reviews = [
    "खाना चिसो थियो र स्वाद पनि राम्रो थिएन।",
    "कर्मचारीहरूको व्यवहार निकै नराम्रो थियो।",
    "रेस्टुरेन्ट फोहोर र अव्यवस्थित थियो।",
    "खानाको मूल्य धेरै महँगो थियो।",
    "सेवा निकै ढिलो थियो र मेरो अनुभव नराम्रो रह्यो।"
]

# Callback to select a sample review
def select_review(review):
    st.session_state.review_input = review

# ==========================================
# 7. POSITIVE REVIEW BUTTONS
# ==========================================

st.markdown("### 🟢 Positive Reviews")

positive_cols = st.columns(2)

for i, review in enumerate(positive_reviews):

    with positive_cols[i % 2]:

        st.button(
            review,
            key=f"positive_{i}",
            use_container_width=True,
            on_click=select_review,
            args=(review,)
        )

# ==========================================
# 8. NEGATIVE REVIEW BUTTONS
# ==========================================

st.markdown("### 🔴 Negative Reviews")

negative_cols = st.columns(2)

for i, review in enumerate(negative_reviews):

    with negative_cols[i % 2]:

        st.button(
            review,
            key=f"negative_{i}",
            use_container_width=True,
            on_click=select_review,
            args=(review,)
        )

# ==========================================
# 9. USER INPUT
# ==========================================

st.markdown(
    '<p class="input-heading">✍️ Enter Your Nepali Text</p>',
    unsafe_allow_html=True
)

sentence = st.text_area(
    "नेपाली वाक्य लेख्नुहोस्:",
    placeholder="उदाहरण: यो चलचित्र निकै राम्रो छ...",
    height=130,
    key="review_input"
)

# ==========================================
# 10. SENTIMENT PREDICTION
# ==========================================

if st.button(
    "🔍 Analyze Sentiment",
    type="primary",
    use_container_width=True
):

    if sentence.strip():

        inputs = tokenizer(
            sentence,
            return_tensors="pt",
            truncation=True,
            max_length=128
        )

        with torch.no_grad():

            outputs = model(**inputs)

            probabilities = torch.softmax(
                outputs.logits,
                dim=1
            )[0]

        scores = {
            model.config.id2label[i]: probabilities[i].item()
            for i in range(len(probabilities))
        }

        predicted = max(scores, key=scores.get)

        confidence = scores[predicted] * 100

        st.divider()

        st.subheader("📊 Sentiment Analysis Result")

        if predicted.lower() in ["positive", "label_1"]:

            st.success(
                "😊 Positive Sentiment | सकारात्मक भावना"
            )

        elif predicted.lower() in ["negative", "label_0"]:

            st.error(
                "☹️ Negative Sentiment | नकारात्मक भावना"
            )

        else:

            st.info(f"Predicted Sentiment: {predicted}")

        st.metric(
            label="Prediction Confidence",
            value=f"{confidence:.2f}%"
        )

        st.subheader("Sentiment Probabilities")

        for label, score in scores.items():

            st.write(
                f"**{label}** — {score * 100:.2f}%"
            )

            st.progress(float(score))

    else:

        st.warning("Please enter a Nepali sentence first.")

# ==========================================
# 11. FOOTER
# ==========================================

st.markdown(
    """
    <div class="footer">
        <p>🇳🇵 Built for Nepali Language Understanding</p>
        <p>Powered by Fine-tuned XLM-RoBERTa</p>
        <p>Natural Language Processing | Artificial Intelligence</p>
    </div>
    """,
    unsafe_allow_html=True
)
