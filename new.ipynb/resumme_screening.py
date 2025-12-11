
import numpy as np
import streamlit as st
import pandas as pd
df = pd.read_csv("new.ipynb/UpdatedResumeDataSet.csv")
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def clean_resume(text):
    text = str(text)                     
    text = text.lower()                   
    text = re.sub(r'http\S+', '', text)   
    text = re.sub(r'[^a-zA-Z ]', ' ', text) 
    text = re.sub(r'\s+', ' ', text) 
    
    words = text.split()
    
    words = [i for i in words if i not in stop_words] 
    
    return " ".join(words)


df["clean_resume"] = df["Resume"].apply(clean_resume)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df["clean_resume"], df["Category"],test_size=0.2, random_state=42, stratify=df["Category"])

from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer(max_features=5000)   
X_train = tfidf.fit_transform(X_train)

X_test = tfidf.transform(X_test)

from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_train= le.fit_transform(y_train)

y_test = le.transform(y_test)

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=2000)
model.fit(X_train, y_train)

st.title("Job Role Predictor")
st.write("Paste your resume text below:")
import matplotlib.pyplot as plt

resume_text = st.text_area("Resume Text:")


if st.button("Predict Category"):
    if resume_text:
        clean_text = clean_resume(resume_text)
        vector = tfidf.transform([clean_text])
        pred = model.predict(vector)
        category = le.inverse_transform(pred)
        st.success(f"Category: {category[0]}")
        pred_prob = model.predict_proba(vector)[0]
        fig, ax = plt.subplots(figsize=(8,4))
        ax.barh(le.classes_, pred_prob)
        ax.set_xlabel("Probability")
        ax.set_title("Prediction Probabilities")
        ax.invert_yaxis()
        st.pyplot(fig)

    else:
        st.warning("Please enter  agine resume text.")


