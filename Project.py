import subprocess
import sys

REQUIRED = ["pandas", "scikit-learn"]

for pkg in REQUIRED:
    try:
        __import__(pkg if pkg != "scikit-learn" else "sklearn")
    except ImportError:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", pkg],
            stdout=subprocess.DEVNULL,
        )

import random
import string

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

print("=" * 60)
print("DATA COLLECTION")
print("=" * 60)

spam_messages = [
    "Congratulations! You won a free iPhone",
    "Claim your cash prize now",
    "You have been selected for a lucky draw",
    "Earn money online without investment",
    "Get free recharge instantly",
    "Exclusive offer just for you",
    "Win a brand new car today",
    "Click here to claim your reward",
    "Limited time loan approval available",
    "Your account has won bonus cash",
]

ham_messages = [
    "Can you send me the assignment?",
    "Let's meet after class",
    "Where are you right now?",
    "I will call you later",
    "Please bring the notes tomorrow",
    "Dinner is ready",
    "How was your exam?",
    "I am on my way",
    "Don't forget the meeting",
    "See you tomorrow",
]

dataset = []

for _ in range(50):
    msg = random.choice(spam_messages) + " " + str(random.randint(100, 999))
    dataset.append([msg, 1])

for _ in range(50):
    msg = random.choice(ham_messages) + " " + random.choice(["okay", "fine", "sure", "thanks"])
    dataset.append([msg, 0])

random.shuffle(dataset)

df = pd.DataFrame(dataset, columns=["Message", "Label"])

print("\nSample Dataset:\n")
print(df.head())

print("\n" + "=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

def clean_text(text):
    text = text.lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text

df["Clean_Message"] = df["Message"].apply(clean_text)

print("\nCleaned Messages:\n")
print(df[["Message", "Clean_Message"]].head())

print("\n" + "=" * 60)
print("TEXT REPRESENTATION")
print("=" * 60)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["Clean_Message"])
y = df["Label"]

print("\nTotal Unique Words:", len(vectorizer.get_feature_names_out()))
print("Text Vector Shape :", X.shape)

print("\n" + "=" * 60)
print("MODEL TRAINING")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

print("\n" + "=" * 60)
print("MODEL TESTING")
print("=" * 60)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=["Ham", "Spam"]))

print("\n" + "=" * 60)
print("SPAM MESSAGE PREDICTION")
print("=" * 60)

user_message = input("\nEnter a message to check: ")
clean_user_message = clean_text(user_message)
user_vector = vectorizer.transform([clean_user_message])
prediction = model.predict(user_vector)

if prediction[0] == 1:
    print("\nRESULT: This message is SPAM")
else:
    print("\nRESULT: This message is NOT SPAM")