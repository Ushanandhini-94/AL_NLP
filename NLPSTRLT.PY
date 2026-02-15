import streamlit as st
import pickle

model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Sentiment Analysis Dashboard")

user_input = st.text_area("Enter a review:")

if st.button("Predict"):
    transformed = vectorizer.transform([user_input])
    prediction = model.predict(transformed)
    st.write("Sentiment:", prediction[0])
