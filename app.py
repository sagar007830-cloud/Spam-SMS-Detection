import streamlit as st
import joblib
import re
from pathlib import Path
from langdetect import detect, DetectorFactory
DetectorFactory.seed = 0

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# ---------------- PROJECT PATH ----------------

BASE_DIR = Path(__file__).resolve().parent

# Load trained model and vectorizer
model = joblib.load(BASE_DIR / "models" / "spam_model.pkl")
tfidf = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")


# ---------------- PREPROCESSING ----------------

def preprocess_message(message):
    message = message.lower().strip()
    message = re.sub(r"\s+", " ", message)
    message = re.sub(r"[^\w\s]", "", message)
    return message.strip()


# ---------------- PREDICTION ----------------

def predict_message(message):
    processed_message = preprocess_message(message)

    vectorized_message = tfidf.transform([processed_message])

    prediction = model.predict(vectorized_message)[0]

    probabilities = model.predict_proba(vectorized_message)[0]

    confidence = max(probabilities) * 100

    return prediction, confidence

# ---------------- EXPLAINABLE AI ----------------


def explain_message(message, prediction, top_n=5):
    processed_message = preprocess_message(message)

    tokens = processed_message.split()

    spam_index = list(model.classes_).index("spam")
    ham_index = list(model.classes_).index("ham")

    feature_difference = (
        model.feature_log_prob_[spam_index]
        - model.feature_log_prob_[ham_index]
    )

    token_scores = {}
    
    for token in tokens:
        token_vector = tfidf.transform([token])

        score = (
            token_vector.toarray()[0] * feature_difference
        ).sum()

        token_scores[token] = score

    print("Token Scores:", token_scores)
    print("All Tokens:", tokens)
    
    if prediction == "spam":
        title = "Words Supporting SPAM Prediction"
        sorted_tokens = sorted(
            token_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        important_words = [
            word for word, score in sorted_tokens if score > 0
        ][:top_n]

    else:
        title = "Words Supporting HAM Prediction"
        sorted_tokens = sorted(
            token_scores.items(),
            key=lambda x: x[1]
        )
        important_words = [
            word for word, score in sorted_tokens if score < 0
        ][:top_n]

    return title, important_words

# ---------------- URL DETECTION ----------------

def detect_urls(message):

    url_pattern = r'https?://\S+|www\.\S+'

    urls = re.findall(url_pattern, message)

    return urls

# ---------------- SUSPICIOUS URL CHECKER ----------------

def check_suspicious_url(url):

    suspicious_indicators = []

    if url.startswith("http://"):
        suspicious_indicators.append("Uses HTTP instead of HTTPS")

    if re.search(r'@', url):
        suspicious_indicators.append("Contains @ symbol")

    if re.search(r'\b(?:\d{1,3}\.){3}\d{1,3}\b', url):
        suspicious_indicators.append("Contains IP address wording")

    if len(url) > 100:
        suspicious_indicators.append("Unusually long URL")

    return suspicious_indicators

# ---------------- LANGUAGE DETECTION ----------------

def detect_language(message):

    try:
        language = detect(message)

        language_names = {
            "en": "English",
            "hi": "Hindi",
            "fr": "French",
            "es": "Spanish",
            "de": "German"
        }

        return language_names.get(language, language.upper())

    except:
        return "Unable to detect"

# ---------------- SESSION HISTORY ----------------

if "history" not in st.session_state:
    st.session_state.history = []


# ---------------- MODERN UI CSS ----------------

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background:
        radial-gradient(circle at top left, #064e3b 0%, transparent 35%),
        radial-gradient(circle at bottom right, #14532d 0%, transparent 30%),
        linear-gradient(135deg, #030b08, #071a12, #020806);
    color: #f8fafc;
}

/* HEADER */
header {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1250px;
}

/* HERO */
.hero {
    background: linear-gradient(120deg, #052e16, #064e3b, #14532d);
    padding: 45px 25px;
    border-radius: 25px;
    text-align: center;
    border: 1px solid #d4af37;
    box-shadow: 0 10px 40px rgba(16,185,129,0.15);
    margin-bottom: 35px;
}

.hero h1 {
    color: #facc15;
    font-size: 46px;
    font-weight: 900;
    letter-spacing: 1px;
}

.hero p {
    color: #d1fae5;
    font-size: 17px;
}

/* SECTION TITLES */
.section-title {
    color: #facc15;
    font-size: 26px;
    font-weight: 800;
    margin-top: 30px;
    margin-bottom: 20px;
}

/* DASHBOARD CARDS */
.card {
    background: linear-gradient(145deg, #10291e, #071a12);
    padding: 28px;
    border-radius: 20px;
    border: 1px solid #b89635;
    text-align: center;
    box-shadow: 0 8px 25px rgba(0,0,0,0.35);
    margin-bottom: 20px;
    transition: 0.3s ease;
}

.card:hover {
    border-color: #facc15;
    box-shadow: 0 0 25px rgba(250,204,21,0.15);
    transform: translateY(-4px);
}

.card h2 {
    color: #facc15;
    font-size: 34px;
}

.card p {
    color: #d1fae5;
    font-size: 15px;
}

/* TEXT AREA */
.stTextArea textarea {
    background-color: #0b1c13 !important;
    color: #ffffff !important;
    border: 1px solid #10b981 !important;
    border-radius: 15px !important;
}

.stTextArea textarea:focus {
    border: 1px solid #facc15 !important;
    box-shadow: 0 0 12px rgba(250,204,21,0.2) !important;
}

.stTextArea label {
    color: #facc15 !important;
    font-weight: bold;
}

/* BUTTONS */
.stButton button,
.stFormSubmitButton button {
    width: 100%;
    background: linear-gradient(90deg, #b89635, #facc15, #d4af37);
    color: #071a12 !important;
    border: none;
    border-radius: 13px;
    height: 52px;
    font-size: 17px;
    font-weight: 800;
    transition: 0.3s;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: linear-gradient(90deg, #facc15, #fde68a);
    box-shadow: 0 5px 22px rgba(250,204,21,0.3);
    color: #030b08 !important;
}

/* METRICS */
[data-testid="stMetric"] {
    background: linear-gradient(135deg, #10291e, #071a12);
    padding: 18px;
    border-radius: 16px;
    border: 1px solid #b89635;
}

[data-testid="stMetricLabel"] {
    color: #d1fae5 !important;
}

[data-testid="stMetricValue"] {
    color: #facc15 !important;
}

/* HISTORY TABLE */
[data-testid="stDataFrame"] {
    border: 1px solid #b89635;
    border-radius: 15px;
}

/* FOOTER */
.footer {
    text-align: center;
    color: #facc15;
    margin-top: 50px;
    padding: 25px;
    border-top: 1px solid #b89635;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HERO HEADER ----------------

st.markdown("""
<div class="hero">
    <h1>🛡️ SpamGuard AI 2.0</h1>
    <p>Next Generation Intelligent SMS Detection System</p>
    <p>⚡ AI Powered • NLP Based • Real-Time SMS Analysis</p>
</div>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD STATISTICS ----------------

total_messages = len(st.session_state.history)

spam_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "SPAM"
)

safe_count = sum(
    1 for item in st.session_state.history
    if item["Prediction"] == "HAM"
)

st.markdown(
    '<div class="section-title">📊 Dashboard Overview</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="card">
        <h2>📩 {total_messages}</h2>
        <p>Total Messages Analyzed</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div class="card">
        <h2>🚨 {spam_count}</h2>
        <p>Spam Messages Detected</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown(f"""
    <div class="card">
        <h2>✅ {safe_count}</h2>
        <p>Ham Messages Detected</p>
    </div>
    """, unsafe_allow_html=True)


# ---------------- SMS DETECTION ----------------


st.markdown(
    '<div class="section-title">🔍 Intelligent SMS Scanner</div>',
    unsafe_allow_html=True
)

st.write("Enter an SMS message below to analyze its content.")

with st.form("sms_form"):

    message = st.text_area(
        "Your SMS Message",
        placeholder="Example: Congratulations! You have won a free prize...",
        height=150
    )

    submitted = st.form_submit_button("🚀 Analyze Message")

    if submitted:

        if message.strip():

            prediction, confidence = predict_message(message)

            explanation_title, important_words = explain_message(
                message, prediction
            )

            # Detect URLs and languages in SMS
            detected_urls = detect_urls(message)

            detected_language = detect_language(message)

            url_analysis = {}

            for url in detected_urls:
                url_analysis[url] = check_suspicious_url(url)

        

            st.session_state.history.append({
                "SMS Message": message,
                "Prediction": prediction.upper(),
                "Confidence": f"{confidence:.2f}%"
            })

            if prediction == "spam":

                st.error("🚨 SPAM MESSAGE DETECTED!")

                st.markdown("""
                <div class="card" style="border:1px solid #ef4444;">
                    <h2 style="color:#fb7185;">🚨 SPAM ALERT</h2>
                    <p>Our AI model classified this message as SPAM.</p>
                </div>
                """, unsafe_allow_html=True)

            else:

                st.success("✅ NOT SPAM - HAM MESSAGE")

                st.markdown("""
                <div class="card" style="border:1px solid #22c55e;">
                    <h2 style="color:#4ade80;">✅ HAM MESSAGE</h2>
                    <p>Our AI model classified this message as HAM.</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown(
                '<div class="section-title">📈 Prediction Confidence</div>',
                unsafe_allow_html=True
            )

            st.progress(int(confidence))

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            # ---------------- LANGUAGE RESULT ----------------

            st.markdown("### 🌐 SMS Language Detection")

            st.info(f"Detected Language: {detected_language}") 

            # ---------------- AI EXPLANATION ----------------

            st.markdown(
                "### 🧠 Why Did AI Make This Prediction?"
            )

            st.info(explanation_title)

            if important_words:

                st.markdown("**Important Text Patterns Detected:**")

                word_display = " ".join(
                    [f"`{word}`" for word in important_words]
                )

                st.markdown(word_display)

            else:

                st.write("No significant words found for explanation.")

            st.caption(
                "These words show model influence, not confirmed evidence of spam."
            )

            # ---------------- URL ANALYSIS RESULTS ----------------

            st.markdown("### 🔗 URL Security Analysis")

            if detected_urls:

                for url, indicators in url_analysis.items():

                    st.write("🔗 Detected URL:", url)

                    if indicators:
                        st.error("⚠️ Suspicious URL Indicators Found")

                        for indicator in indicators:
                            st.write("•", indicator)

                    else:
                        st.success("No basic suspicious indicators detected.")

            else:
                st.info("No URL found in this SMS.")

        else:

            st.warning("⚠️ Please enter a message first.")







# ---------------- ANALYSIS HISTORY ----------------

st.markdown(
    '<div class="section-title">📜 SMS Analysis History</div>',
    unsafe_allow_html=True
)

if st.session_state.history:

    st.dataframe(
        st.session_state.history[::-1],
        use_container_width=True,
        hide_index=True
    )

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

else:
    st.info("No SMS analyzed yet. Your analysis history will appear here.")


# ---------------- ABOUT SECTION ----------------

st.markdown(
    '<div class="section-title">💡 About SpamGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="card" style="text-align:left;">

    <h3 style="color:#67e8f9;">About Our Project</h3>

    <p>
    SpamGuard AI is a Machine Learning based SMS Spam Detection System.
    It uses Natural Language Processing and TF-IDF feature extraction
    to classify SMS messages into Spam and Ham categories.
    </p>

    <p>
    <b style="color:#a5b4fc;">Technologies:</b>
    Python | Streamlit | Scikit-learn | NLP | TF-IDF | Naive Bayes
    </p>

</div>
""", unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("""
<div class="footer">
    <h4>🛡️ SpamGuard AI 2.0</h4>
    <p>College Mini Project | 2026</p>
    <p>Developed with Python & Machine Learning</p>
</div>
""", unsafe_allow_html=True)