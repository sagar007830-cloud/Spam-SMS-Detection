import streamlit as st
import joblib
from pathlib import Path

# Project folder path
BASE_DIR = Path(__file__).resolve().parent

# Load trained ML files
model = joblib.load(BASE_DIR / "models" / "spam_model.pkl")

tfidf = joblib.load(BASE_DIR / "models" / "tfidf_vectorizer.pkl")

stop_words = joblib.load(BASE_DIR / "models" / "stopwords.pkl")

def preprocess_message(message):
    words = message.lower().split()

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(filtered_words)

def predict_message(message):
    processed_message = preprocess_message(message)

    vectorized_message = tfidf.transform([processed_message])

    prediction = model.predict(vectorized_message)[0]

    probabilities = model.predict_proba(vectorized_message)[0]

    confidence = max(probabilities) * 100

    return prediction, confidence

# Initialize Analysis History
if "history" not in st.session_state:
    st.session_state.history = []

st.set_page_config(
    page_title="SpamGuard AI",
    page_icon="🛡️",
    layout="wide"
)

# CSS DESIGN
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080d1c, #111a32);
    color: white;
}

header {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
}

.hero {
    background: linear-gradient(120deg, #172554, #312e81, #581c87);
    padding: 40px;
    border-radius: 22px;
    text-align: center;
    border: 1px solid #3730a3;
    margin-bottom: 30px;
}

.hero h1 {
    font-size: 42px;
    color: white;
    margin-bottom: 10px;
}

.hero p {
    color: #c7d2fe;
    font-size: 17px;
}

.card {
    background: #17213a;
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #263653;
    text-align: center;
    margin-bottom: 20px;
}

.card h2 {
    color: #818cf8;
    font-size: 30px;
}

.card p {
    color: #cbd5e1;
    font-size: 15px;
}

.section-title {
    color: #a5b4fc;
    font-size: 25px;
    font-weight: bold;
    margin-top: 20px;
}

.stTextArea textarea {
    background-color: #17213a !important;
    color: white !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
}

.stTextArea label {
    color: #e2e8f0 !important;
}

.stButton button {
    width: 100%;
    background: linear-gradient(90deg, #4f46e5, #9333ea);
    color: white;
    border: none;
    border-radius: 12px;
    height: 48px;
    font-size: 17px;
    font-weight: bold;
}

.stButton button:hover {
    background: linear-gradient(90deg, #6366f1, #a855f7);
    color: white;
    border: none;
}

.footer {
    text-align: center;
    color: #64748b;
    margin-top: 50px;
}

</style>
""", unsafe_allow_html=True)


# HEADER
st.markdown("""
<div class="hero">
    <h1>🛡️ SpamGuard AI</h1>
    <p>Intelligent SMS Spam Detection System</p>
    <p>Protect yourself from unwanted and suspicious messages.</p>
</div>
""", unsafe_allow_html=True)



# STATISTICS DASHBOARD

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
    '<div class="section-title">📊 Dashboard Statistics</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
    <div class="card">
        <h2>📩 {total_messages}</h2>
        <p>Total Messages Checked</p>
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
        <p>Safe Messages Detected</p>
    </div>
    """, unsafe_allow_html=True)



# SMS DETECTION SECTION
st.markdown(
    '<div class="section-title">🔍 Check Your SMS</div>',
    unsafe_allow_html=True
)

st.write("Enter your message below to analyze it.")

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

        st.session_state.history.append({
            "SMS Message": message,
            "Prediction": prediction.upper(),
            "Confidence": f"{confidence:.2f}%"
        })

        if prediction == "spam":

            st.markdown("""
            <div style="
                background: linear-gradient(120deg, #7f1d1d, #450a0a);
                padding: 25px;
                border-radius: 15px;
                border: 1px solid #ef4444;
                text-align: center;">
                <h2 style="color:white;">🚨 SPAM MESSAGE</h2>
                <p style="color:#fecaca;">Suspicious message detected!</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown("""
            <div style="
                background: linear-gradient(120deg, #14532d, #052e16);
                padding: 25px;
                border-radius: 15px;
                border: 1px solid #22c55e;
                text-align: center;">
                <h2 style="color:white;">✅ NOT SPAM</h2>
                <p style="color:#bbf7d0;">Legitimate message detected!</p>
            </div>
            """, unsafe_allow_html=True)

        st.write("### 📊 Prediction Confidence")

        st.progress(int(confidence))

        st.metric("Model Confidence", f"{confidence:.2f}%")

    else:
        st.warning("⚠️ Please enter a message first.")

# ANALYSIS HISTORY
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

# ABOUT SECTION
st.markdown('<div class="section-title">💡 About SpamGuard AI</div>',
            unsafe_allow_html=True)

st.markdown("""
<div class="card" style="text-align:left;">
    <p>
    SpamGuard AI is a machine learning based SMS detection system.
    It is designed to identify suspicious messages and help users
    distinguish between Spam and legitimate SMS messages.
    </p>
    <p>
    <b>Technology:</b> Python | Streamlit | Scikit-learn | NLP | TF-IDF
    </p>
</div>
""", unsafe_allow_html=True)


# FOOTER
st.markdown("""
<div class="footer">
    <p>🛡️ SpamGuard AI | College Mini Project 2026</p>
    <p>Developed with Python & Machine Learning</p>
</div>
""", unsafe_allow_html=True)