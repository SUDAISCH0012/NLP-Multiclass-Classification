"""
train.py
--------
End-to-end training pipeline for Financial PhraseBank sentiment classification
(negative / neutral / positive).

Run:  python train.py
Creates:
    models/vectorizer.pkl, models/model.pkl, models/metrics.json
    outputs/*.png, outputs/model_comparison.csv, outputs/classification_report_best.txt
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from preprocess import clean_text

RANDOM_STATE = 42
DATA_PATH = "data/all-data.csv"
CLASSES = ["negative", "neutral", "positive"]

# ---------------------------------------------------------------- 1. LOAD DATA
# The Kaggle file has NO header row; column 1 = sentiment, column 2 = sentence.
df = pd.read_csv(DATA_PATH, encoding="latin-1", names=["label", "text"])
print("=" * 60, "\n1. DATASET INFORMATION\n" + "=" * 60)
print("Input column : text   |   Target column : label")
print("Shape        :", df.shape)
df.info()
print("\nClass distribution:\n", df["label"].value_counts())
print("\nClass distribution (%):\n", (df["label"].value_counts(normalize=True) * 100).round(2))

# ------------------------------------------------- 2. MISSING VALUES / DUPLICATES
print("\n" + "=" * 60, "\n2. DATA QUALITY CHECKS\n" + "=" * 60)
print("Missing values:\n", df.isnull().sum())
n_dup = df.duplicated().sum()
print(f"\nExact duplicate rows : {n_dup}")
conflict = df.groupby("text")["label"].nunique()
print("Same text with different labels:", int((conflict > 1).sum()))
df = df.drop_duplicates().reset_index(drop=True)
df = df[df["text"].str.strip() != ""]
print("Shape after removing duplicates:", df.shape)

# ----------------------------------------------------------------- EDA PLOTS
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(figsize=(6, 4))
order = df["label"].value_counts().index
sns.countplot(data=df, x="label", order=order, hue="label", palette="viridis", legend=False, ax=ax)
for p in ax.patches:
    ax.annotate(int(p.get_height()), (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom")
ax.set_title("Class distribution")
plt.tight_layout(); plt.savefig("outputs/class_distribution.png", dpi=150); plt.close()

df["n_words"] = df["text"].str.split().str.len()
fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(df["n_words"], bins=30, ax=ax, color="steelblue")
ax.set_title("Sentence length (words)"); ax.set_xlabel("words")
plt.tight_layout(); plt.savefig("outputs/text_length.png", dpi=150); plt.close()

# ----------------------------------------------------------- 3. PREPROCESSING
print("\n" + "=" * 60, "\n3. PREPROCESSING\n" + "=" * 60)
df["clean"] = df["text"].apply(clean_text)
for i in range(3):
    print(f"RAW  : {df['text'][i]}\nCLEAN: {df['clean'][i]}\n")
df = df[df["clean"].str.strip() != ""].reset_index(drop=True)

# -------------------------------------------------------- 4. TRAIN / TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, stratify=df["label"], random_state=RANDOM_STATE)
print(f"Train: {len(X_train)}  |  Test: {len(X_test)} (stratified 80/20)")

# --------------------------------------------------- 5. TEXT REPRESENTATION
# TF-IDF with unigrams + bigrams. Fit on TRAIN only (no data leakage).
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
Xtr = vectorizer.fit_transform(X_train)
Xte = vectorizer.transform(X_test)
print("TF-IDF matrix (train):", Xtr.shape)

# ----------------------------------------------------------------- 6. MODELS
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
    "Logistic Regression": LogisticRegression(C=10, max_iter=2000, class_weight="balanced",
                                              random_state=RANDOM_STATE),
    # CalibratedClassifierCV adds predict_proba to the SVM so the app can show confidence
    "SVM (LinearSVC)": CalibratedClassifierCV(
        LinearSVC(C=0.5, class_weight="balanced", random_state=RANDOM_STATE), cv=5),
    "Decision Tree": DecisionTreeClassifier(max_depth=40, class_weight="balanced",
                                            random_state=RANDOM_STATE),
}

# ------------------------------------------------------------- 7. EVALUATION
print("\n" + "=" * 60, "\n4. TRAINING & EVALUATION\n" + "=" * 60)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
rows, fitted, cms = [], {}, {}
for name, model in models.items():
    cv_f1 = cross_val_score(model, Xtr, y_train, cv=skf, scoring="f1_macro").mean()
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    rows.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision (macro)": precision_score(y_test, pred, average="macro"),
        "Recall (macro)": recall_score(y_test, pred, average="macro"),
        "F1 (macro)": f1_score(y_test, pred, average="macro"),
        "F1 (weighted)": f1_score(y_test, pred, average="weighted"),
        "CV F1 (macro, 5-fold train)": cv_f1,
    })
    fitted[name] = (model, pred)
    cms[name] = confusion_matrix(y_test, pred, labels=CLASSES)
    print(f"\n--- {name} ---")
    print(classification_report(y_test, pred, digits=3))

results = pd.DataFrame(rows).set_index("Model").round(4)
print("\nMODEL COMPARISON\n", results)
results.to_csv("outputs/model_comparison.csv")

# Confusion matrices: all models in one figure + one per model
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (name, cm) in zip(axes.ravel(), cms.items()):
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES,
                yticklabels=CLASSES, cbar=False, ax=ax)
    ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("outputs/confusion_matrices_all.png", dpi=150); plt.close()

# Model comparison bar chart
ax = results[["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]].plot(
    kind="bar", figsize=(10, 5), rot=15, colormap="viridis")
ax.set_ylim(0.4, 1.0); ax.set_title("Model comparison (test set)"); ax.legend(loc="lower right")
plt.tight_layout(); plt.savefig("outputs/model_comparison.png", dpi=150); plt.close()

# ------------------------------------------------------- 8. SELECT BEST MODEL
# Macro-F1 is used because classes are imbalanced (accuracy alone hides weak minority classes).
best_name = results["F1 (macro)"].idxmax()
best_model, best_pred = fitted[best_name]
print(f"\nBEST MODEL (by macro F1): {best_name}")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(cms[best_name], annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES,
            yticklabels=CLASSES, ax=ax)
ax.set_title(f"Confusion matrix - {best_name}"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("outputs/confusion_matrix_best.png", dpi=150); plt.close()

with open("outputs/classification_report_best.txt", "w") as f:
    f.write(f"Best model: {best_name}\n\n")
    f.write(classification_report(y_test, best_pred, digits=3))

# ------------------------------------------------------------ 9. SAVE ARTEFACTS
joblib.dump(vectorizer, "models/vectorizer.pkl")
joblib.dump(best_model, "models/model.pkl")
meta = {
    "best_model": best_name,
    "classes": list(best_model.classes_),
    "n_samples": int(len(df)),
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "metrics": results.loc[best_name].to_dict(),
    "all_models": results.to_dict(orient="index"),
}
with open("models/metrics.json", "w") as f:
    json.dump(meta, f, indent=2)
print("\nSaved: models/model.pkl, models/vectorizer.pkl, models/metrics.json")

# ---------------------------------------------------------- 10. QUICK SANITY TEST
loaded_v = joblib.load("models/vectorizer.pkl"); loaded_m = joblib.load("models/model.pkl")
for s in ["Net sales increased by 20% and profit rose strongly.",
          "The company reported a loss and will lay off 200 employees.",
          "The meeting will be held at the head office on Monday."]:
    v = loaded_v.transform([clean_text(s)])
    print(f"{loaded_m.predict(v)[0]:9s} <- {s}")
