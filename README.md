Sarcasm Detection Using Machine Learning

A simple yet effective sarcasm classifier built using TF-IDF vectorization and Logistic Regression.
The model is trained on the Sarcasm Headlines Dataset and evaluates sarcasm in news headlines.

# Features

Loads and preprocesses a JSON dataset

Converts text into TF-IDF vectors

Trains a Logistic Regression classifier

Generates:

Classification report

Confusion matrix

Detailed predictions for 100 test samples

Allows prediction of new custom headlines

# Project Structure
sarcasm-detection/
│── sarcasm_model.py
│── Sarcasm_Headlines_Dataset.json
│── requirements.txt
│── README.md

# Dataset

This project uses the Sarcasm Headlines Dataset, where each row contains:

"headline" – news headline

"is_sarcastic" – 1 if sarcastic, 0 if not

Make sure the JSON file is in the project folder.

# Installation
1️# Create and activate a virtual environment (Windows)
python -m venv .venv
.\.venv\Scripts\activate

2️# Install dependencies
pip install -r requirements.txt

# Running the Project

Execute the training + evaluation script:

python sarcasm_model.py


You will see:

Dataset summary

Train/Test split

Classification report

Confusion matrix

Predictions for 100 sample headlines

# Predicting Custom Headlines

Add this function inside your script to test any headline:

def predict_sarcasm(text):
    vector = vectorizer.transform([text])
    pred = model.predict(vector)[0]
    return "Sarcastic" if pred == 1 else "Not Sarcastic"

print(predict_sarcasm("Jessica Simpson's HSN appearance has some scratching their heads"))


Output:

Sarcastic

# Model Used

TF-IDF Vectorizer (5000 features, English stopwords)

Logistic Regression classifier

Train/Test Split: 80/20

# Requirements
pandas
scikit-learn
numpy

Future Improvements

Use Word Embeddings (Word2Vec, GloVe)

Train a Deep Learning model (LSTM, BERT)

Build a FastAPI endpoint for online sarcasm prediction