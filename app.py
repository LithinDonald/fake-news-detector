import streamlit as st
import pickle

# Load model and vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Title
st.title("📰 Fake News Detector")
st.write("Enter a news article below to check whether it is Fake or Real.")

# Input box
news_text = st.text_area("Paste News Article Text Here:")

# Prediction function
def predict_news(text):
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)

    if prediction[0] == 0:
        return "❌ Fake News"
    else:
        return "✅ Real News"

# Button
if st.button("Check News"):
    if news_text.strip() == "":
        st.warning("Please enter some text!")
    else:
        result = predict_news(news_text)
        st.success(result)
