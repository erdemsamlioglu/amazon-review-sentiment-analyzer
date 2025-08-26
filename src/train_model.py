import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
from pathlib import Path

from preprocess import load_and_label_data

df = load_and_label_data("data/raw/amazon_reviews.csv")

min_class_size = df["label"].value_counts().min()
df = (
    df.groupby("label")
    .apply(lambda x: x.sample(n=min_class_size, random_state=42))
    .reset_index(drop=True)
)


X_train, X_test, y_train, y_test = train_test_split(
    df["reviews.text"], df["label"], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = LogisticRegression(class_weight="balanced")
model.fit(X_train_vec, y_train)

y_pred = model.predict(X_test_vec)
report = classification_report(y_test, y_pred)
print(report)

Path("models").mkdir(parents=True, exist_ok=True)
joblib.dump(model, "models/sentiment_model.joblib")
joblib.dump(vectorizer, "models/tfidf_vectorizer.joblib")

with open("models/classification_report.txt", "w") as f:
    f.write(report)