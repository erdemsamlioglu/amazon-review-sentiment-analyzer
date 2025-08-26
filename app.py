import streamlit as st
import joblib
from src.predict import predict_sentiment

model = joblib.load("models/sentiment_model.joblib")
vectorizer = joblib.load("models/tfidf_vectorizer.joblib")

st.set_page_config(page_title="Amazon Review Sentiment Analyzer")
st.title("📝 Amazon Review Sentiment Analyzer")
st.write("Paste an Amazon review and we'll predict if it's **positive** or **negative**.")

review = st.text_area("Enter your review here:")

if st.button("Analyze"):
    if review.strip() == "":
        st.warning("Please enter a review.")
    else:
        label, prob = predict_sentiment(review, model, vectorizer)
        st.markdown(f"**Prediction:** `{label}`")
        #st.markdown(f"**Confidence:** `{prob:.2f}`")

