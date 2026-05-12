import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_models():
    fake_news_model = pipeline("text-classification", model="hamzab/roberta-fake-news-classification")
    sentiment_model = pipeline("sentiment-analysis")
    return fake_news_model, sentiment_model

fake_news_model, sentiment_model = load_models()

st.title("Fake News Detection with Bias Analysis")

news = st.text_area("Enter News Text")

if st.button("Analyze"):
    if news.strip() != "":
        fake_result = fake_news_model(news)[0]
        sentiment_result = sentiment_model(news)[0]

        if fake_result["label"] == "FAKE":
            st.error(f"FAKE ({round(fake_result['score']*100,2)}%)")
        else:
            st.success(f"REAL ({round(fake_result['score']*100,2)}%)")

        st.subheader("Bias Analysis")
        st.write(f"Sentiment: {sentiment_result['label']} ({round(sentiment_result['score']*100,2)}%)")
    else:
        st.warning("Enter some text first")
