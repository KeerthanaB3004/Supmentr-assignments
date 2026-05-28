import pandas as pd
import pickle
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample

# =========================
# LOAD KAGGLE DATA
# =========================
fake = pd.read_csv(r"C:\Users\keert\OneDrive\Desktop\Supmentr-assignments\April_Assignmants\3rd_april\Fake.csv")
real = pd.read_csv(r"C:\Users\keert\OneDrive\Desktop\Supmentr-assignments\April_Assignmants\3rd_april\True.csv")

fake["label"] = 0
real["label"] = 1

kaggle_df = pd.concat([fake, real]).reset_index(drop=True)
kaggle_df = kaggle_df[["text", "label"]]

# =========================
# LOAD LIAR DATA
# =========================
liar_df = pd.read_csv("liar_test.csv")
liar_df = liar_df[["text", "label"]]

# =========================
# CLEAN TEXT
# =========================
def clean_text(text):
    text = re.sub(r'Reuters.*?-', '', str(text))
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text.lower()

kaggle_df["text"] = kaggle_df["text"].apply(clean_text)
liar_df["text"] = liar_df["text"].apply(clean_text)

# =========================
# COMBINE DATA
# =========================
combined_df = pd.concat([kaggle_df, liar_df]).sample(frac=1, random_state=42)

# =========================
# CHECK DISTRIBUTION
# =========================
print("Before Balancing:")
print(combined_df["label"].value_counts())

# =========================
# BALANCE DATASET
# =========================
df_fake = combined_df[combined_df["label"] == 0]
df_real = combined_df[combined_df["label"] == 1]

df_real_upsampled = resample(
    df_real,
    replace=True,
    n_samples=len(df_fake),
    random_state=42
)

balanced_df = pd.concat([df_fake, df_real_upsampled])
balanced_df = balanced_df.sample(frac=1, random_state=42)

print("\nAfter Balancing:")
print(balanced_df["label"].value_counts())

# =========================
# FEATURES
# =========================
X = balanced_df["text"]
y = balanced_df["label"]

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=30000,
    ngram_range=(1,2),
    min_df=5,
    max_df=0.8
)

X_vec = vectorizer.fit_transform(X)

# =========================
# SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# MODEL (BALANCED)
# =========================
model = LogisticRegression(max_iter=2000, class_weight="balanced")
model.fit(X_train, y_train)

# =========================
# EVALUATE
# =========================
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print("\n🔥 Final Accuracy:", accuracy)

# =========================
# SAVE
# =========================
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model Saved Successfully!")