import os
import pickle
import string

import nltk
import numpy as np
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


st.set_page_config(page_title="Verity Lens - Fake News Detector", layout="wide")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "Sentiment_model_.keras")
TOKENIZER_PATH = os.path.join(BASE_DIR, "tokenizer.pkl")



@st.cache_resource
def load_assets():
    for resource in ("stopwords", "punkt", "punkt_tab", "wordnet"):
        nltk.download(resource, quiet=True)

    model = load_model(MODEL_PATH, compile=False)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()

    return model, tokenizer, stop_words, lemmatizer


model, tokenizer, stop_words, lemmatizer = load_assets()



def preprocess_text(text: str) -> str:
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]

    return " ".join(tokens)


def predict_news(text: str):
    processed = preprocess_text(text)

    sequence = tokenizer.texts_to_sequences([processed])
    padded = pad_sequences(sequence, maxlen=120, padding="post", truncating="post")

    prediction = model.predict(padded, verbose=0)

    class_index = int(np.argmax(prediction[0]))
    confidence = float(prediction[0][class_index])

    label_map = {0: "Fake", 1: "Real"}
    return label_map[class_index], confidence



st.title("🔎 Verity Lens - Fake News Detector")

news_text = st.text_area("Enter News Text", height=200)

if st.button("Analyze"):
    if news_text.strip() == "":
        st.warning("Please enter some text")
    else:
        with st.spinner("Analyzing..."):
            label, confidence = predict_news(news_text)

        if label == "Fake":
            st.error(f"🚨 Fake News ({confidence:.2%} confidence)")
        else:
            st.success(f"✅ Real News ({confidence:.2%} confidence)")