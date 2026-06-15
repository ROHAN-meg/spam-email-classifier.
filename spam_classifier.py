"""
Spam Email Classifier
----------------------
Concepts used:
- Week 2: Machine Learning (Naive Bayes classification, train/test split, model evaluation)
- Week 4: NLP (text preprocessing, TF-IDF vectorization)

Dataset: SMS Spam Collection (built-in small sample included below).
For a larger dataset, download "spam.csv" from Kaggle:
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset
and place it in this folder, then set USE_CSV = True.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import re

# ----------------------------
# 1. Load Data
# ----------------------------
USE_CSV = True  # set True if you have spam.csv (columns: 'label','text')

if USE_CSV:
    df = pd.read_csv("spam.csv", encoding="latin-1")
    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]
else:
    # Small built-in sample dataset for demo purposes
    data = {
        "text": [
            "Congratulations! You've won a $1000 gift card. Click here to claim now!",
            "Hey, are we still meeting for lunch tomorrow?",
            "URGENT: Your account has been suspended. Verify your details immediately.",
            "Can you send me the report before end of day?",
            "Win a FREE iPhone now! Limited offer, click the link!",
            "Don't forget to bring your laptop to the meeting.",
            "You have been selected for a cash prize. Reply YES to claim.",
            "Let's catch up over coffee this weekend.",
            "Limited time offer! Buy one get one free, click now.",
            "Please review the attached document and send feedback.",
            "Claim your free lottery winnings now by clicking this link!",
            "Reminder: Your dentist appointment is tomorrow at 10 AM.",
            "Get cheap loans approved instantly, no credit check required!",
            "Thanks for the update, I'll get back to you soon.",
            "Your package has been delivered to your doorstep.",
            "Earn money fast working from home, click to start now!",
            "Hi mom, I'll call you after work today.",
            "Exclusive deal just for you! 90% off, click immediately!",
            "Meeting rescheduled to 3 PM, please confirm availability.",
            "Free entry into our weekly draw, text WIN to enter now!"
        ],
        "label": [
            "spam", "ham", "spam", "ham", "spam", "ham", "spam", "ham",
            "spam", "ham", "spam", "ham", "spam", "ham", "ham", "spam",
            "ham", "spam", "ham", "spam"
        ]
    }
    df = pd.DataFrame(data)

print(f"Dataset size: {len(df)} emails/messages")
print(df["label"].value_counts())

# ----------------------------
# 2. Text Preprocessing (NLP - Week 4)
# ----------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)  # remove punctuation/numbers
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(clean_text)

# ----------------------------
# 3. Feature Extraction (TF-IDF)
# ----------------------------
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

# ----------------------------
# 4. Train/Test Split & Model Training (Week 2 - Supervised Learning)
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = MultinomialNB()
model.fit(X_train, y_train)

# ----------------------------
# 5. Evaluation (Week 2 - Model Evaluation metrics)
# ----------------------------
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print(f"Accuracy : {accuracy_score(y_test, y_pred):.2f}")
print(f"Precision: {precision_score(y_test, y_pred, pos_label='spam'):.2f}")
print(f"Recall   : {recall_score(y_test, y_pred, pos_label='spam'):.2f}")
print(f"F1 Score : {f1_score(y_test, y_pred, pos_label='spam'):.2f}")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))

# ----------------------------
# 6. Test with Custom Messages
# ----------------------------
def predict_message(message):
    cleaned = clean_text(message)
    vec = vectorizer.transform([cleaned])
    return model.predict(vec)[0]

print("\n--- Custom Predictions ---")
test_messages = [
    "Congratulations, you have won a free vacation! Click to claim.",
    "Hey, can you send me the meeting notes from today?"
]
for msg in test_messages:
    print(f"'{msg}' -> {predict_message(msg)}")
