import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix


# -----------------------------
# 1. Load Dataset
# -----------------------------

data = pd.read_csv("reviews.csv")

print("Total reviews:", len(data))
print(data.head())


# -----------------------------
# 2. Preprocessing
# -----------------------------

def clean_text(text):

    text = text.lower()
    text = re.sub(r"[^a-z ]", "", text)

    return text


data["clean_review"] = data["review"].apply(clean_text)


# -----------------------------
# 3. Feature Extraction (TF-IDF)
# -----------------------------

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(data["clean_review"]).toarray()

y = data["sentiment"]


# -----------------------------
# 4. Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# -----------------------------
# 5. Naive Bayes Model
# -----------------------------

model = GaussianNB()

model.fit(X_train, y_train)


# -----------------------------
# 6. Prediction
# -----------------------------

pred = model.predict(X_test)


# -----------------------------
# 7. Accuracy
# -----------------------------

acc = accuracy_score(y_test, pred)

print("Accuracy =", acc)


# -----------------------------
# 8. Confusion Matrix
# -----------------------------

cm = confusion_matrix(y_test, pred)

print("Confusion Matrix")
print(cm)


# -----------------------------
# 9. Plot Confusion Matrix
# -----------------------------

plt.imshow(cm)

plt.title("Confusion Matrix")

plt.colorbar()

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()