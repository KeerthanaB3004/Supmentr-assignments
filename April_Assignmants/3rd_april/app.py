import streamlit as st
import pickle
import re

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

def clean_text(text):
    text = re.sub(r'Reuters.*?-', '', str(text))
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text.lower()

st.title("📰 Fake News Detector ")

news = st.text_area("Enter News Text")

if st.button("Predict"):
    if news.strip():
        data = vectorizer.transform([clean_text(news)])
        result = model.predict(data)[0]

        if result == 1:
            st.success("✅ REAL News")
        else:
            st.error("🚨 FAKE News")
    else:
        st.warning("Enter some text")