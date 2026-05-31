import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
import pickle
import os

# --- Page Config ---
st.set_page_config(page_title="Fake News Dethector", page_icon="📰")

st.title("📰  News Detection System")
st.markdown("This app will tell through machine learning whether the news is **real** or **fake**.")

# --- Data Loading & Model Training (Cached for speed) ---
@st.cache_resource
def train_models():
    # Data load karein
    fake_df = pd.read_csv('Fake.csv')
    true_df = pd.read_csv('True.csv')
    fake_df['label'] = 0
    true_df['label'] = 1
    df = pd.concat([fake_df, true_df]).reset_index(drop=True)

    X = df['text']
    y = df['label']

    # Vectorization
    vectorizer = CountVectorizer(stop_words='english', max_features=5000)
    X_vec = vectorizer.fit_transform(X)

    # Train models
    nb = MultinomialNB().fit(X_vec, y)
    lr = LogisticRegression(max_iter=1000).fit(X_vec, y)
    svm = LinearSVC(max_iter=2000).fit(X_vec, y)
    
    return vectorizer, nb, lr, svm

# Models ko load/train karein
with st.spinner('Loading models, please wait...'):
    vectorizer, nb, lr, svm = train_models()

# --- User Interface ---
st.subheader("Enter News Text  :")
user_input = st.text_area("Paste news text here", height=200)

# Model selection
model_choice = st.selectbox("Which model does he want??", ("Naive Bayes", "Logistic Regression", "SVM"))

if st.button("Check News"):
    if user_input.strip() == "":
        st.warning("Write some text first! ")
    else:
        # Transform input
        sample_vec = vectorizer.transform([user_input])
        
        # Prediction logic
        if model_choice == "Naive Bayes":
            prediction = nb.predict(sample_vec)[0]
        elif model_choice == "Logistic Regression":
            prediction = lr.predict(sample_vec)[0]
        else:
            prediction = svm.predict(sample_vec)[0]

        # Result Display
        if prediction == 1:
            st.success("✅ This news seems to be **real**.")
        else:
            st.error("🚨 This news seems to be fake. .")

#st.info("Note: For better results, paste the entire article, not just the title..")