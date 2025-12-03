import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# === Step 1: Load the JSON dataset ===
with open("Sarcasm_Headlines_Dataset.json", "r") as file:
    data = [json.loads(line) for line in file]

# === Step 2: Convert to DataFrame ===
df = pd.DataFrame(data)
print(f"\n✅ Dataset loaded with {len(df)} samples")

# === Step 3: Features and Labels ===
X = df["headline"]
y = df["is_sarcastic"]

# === Step 4: Train-test split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"📊 Training on {len(X_train)} samples, testing on {len(X_test)} samples")

# === Step 5: Text Vectorization ===
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# === Step 6: Train classifier ===
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# === Step 7: Evaluate model ===
y_pred = model.predict(X_test_vec)
print("\n📈 Classification Report:")
print(classification_report(y_test, y_pred, target_names=["Not Sarcastic", "Sarcastic"]))

print("\n🧮 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# === Step 8: Detailed Predictions on Sample Test Set ===
print("\n🧠 Detailed Predictions on 100 Test Headlines\n")
X_test_reset = X_test.reset_index(drop=True)
y_test_reset = y_test.reset_index(drop=True)

correct = 0  # For tracking accuracy on these 100 samples

for i in range(100):
    sentence = X_test_reset[i]
    true_label = y_test_reset[i]
    pred_label = model.predict(vectorizer.transform([sentence]))[0]

    prediction = "Sarcastic" if pred_label == 1 else "Not Sarcastic"
    actual = "Sarcastic" if true_label == 1 else "Not Sarcastic"
    result = "✅ Correct" if pred_label == true_label else "❌ Wrong"

    print(f"{i+1:>3}. Headline   : {sentence}")
    print(f"     Actual     : {actual}")
    print(f"     Predicted  : {prediction}")
    print(f"     Result     : {result}")
    print("-" * 100)

    if pred_label == true_label:
        correct += 1

# === Step 9: Summary Report for Sample 100 ===
accuracy_on_100 = (correct / 100) * 100
print(f"\n🔚 Summary: Out of 100 test headlines, {correct} were correctly predicted.")
print(f"🎯 Accuracy on these 100 samples: {accuracy_on_100:.2f}%\n") 