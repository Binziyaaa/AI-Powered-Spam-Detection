import streamlit as st
import pickle
import re
import nltk
nltk.download('stopwords', quiet=True)
from nltk.corpus import stopwords

# ── Load artifacts ────────────────────────────────────────────────────────────
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return ' '.join(w for w in text.split() if w not in stop_words)

# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Spam Detector", page_icon="🛡️")
st.title("🛡️ AI-Powered Spam Detector")
st.markdown("Classifies SMS/Email messages as **Spam** or **Ham (Legitimate)** using NLP + Naive Bayes.")

user_input = st.text_area("✉️ Enter your message here:", height=150,
                           placeholder="e.g. Congratulations! You've won a free iPhone. Click here to claim now!")

if st.button("🔍 Classify"):
    if user_input.strip() == "":
        st.warning("Please enter a message first.")
    else:
        cleaned = clean_text(user_input)
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]

        if pred == 1:
            st.error(f"🚨 **SPAM** detected! (Confidence: {prob[1]*100:.1f}%)")
        else:
            st.success(f"✅ **HAM** – Legitimate message. (Confidence: {prob[0]*100:.1f}%)")

        with st.expander("📊 Model Details"):
            st.write("**Algorithm:** Multinomial Naive Bayes")
            st.write("**Feature Extraction:** TF-IDF Vectorization (5000 features)")
            st.write("**Dataset:** SMS Spam Collection (5,574 messages)")
            st.write("**Accuracy:** ~97.8%")