from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay,
    confusion_matrix
)
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "customer_feedback.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEXT_COLUMN = "feedback_text"
TARGETS = ["sentiment", "complaint_type", "priority"]

def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    required = [TEXT_COLUMN] + TARGETS
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    print(f"Dataset shape: {df.shape}")
    print("\nMissing values:\n", df[required].isnull().sum())
    print("\nDuplicate rows:", int(df.duplicated().sum()))

    # Basic cleaning; preserve labels and make blank feedback safe.
    df = df.drop_duplicates().copy()
    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str).str.strip()
    for target in TARGETS:
        df = df[df[target].notna()]
    df = df[df[TEXT_COLUMN].str.len() > 0].reset_index(drop=True)

    # EDA charts
    for target in TARGETS:
        counts = df[target].value_counts()
        plt.figure(figsize=(10, 5))
        sns.barplot(x=counts.index.astype(str), y=counts.values)
        plt.title(f"Distribution: {target}")
        plt.xlabel(target.replace("_", " ").title())
        plt.ylabel("Number of records")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / f"{target}_distribution.png", dpi=150)
        plt.close()

    X = df[TEXT_COLUMN]
    metrics_summary = {}

    # Traditional NLP model for each target. Pipelines prevent TF-IDF leakage.
    for target in TARGETS:
        print(f"\n{'='*60}\nTraining traditional model: {target}")
        y = df[target].astype(str)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
        )
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=5000, stop_words="english", ngram_range=(1, 2)
            )),
            ("classifier", LogisticRegression(
                max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
            ))
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        report = classification_report(y_test, pred, output_dict=True, zero_division=0)
        metrics_summary[target] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "weighted_f1": float(report["weighted avg"]["f1-score"]),
            "classification_report": classification_report(y_test, pred, zero_division=0)
        }
        joblib.dump(pipe, MODEL_DIR / f"{target}_model.pkl")

        with open(REPORT_DIR / f"{target}_classification_report.txt", "w", encoding="utf-8") as f:
            f.write(classification_report(y_test, pred, zero_division=0))
        disp = ConfusionMatrixDisplay.from_predictions(
            y_test, pred, xticks_rotation="vertical", cmap="Blues", colorbar=False
        )
        disp.ax_.set_title(f"Confusion Matrix: {target}")
        plt.tight_layout()
        plt.savefig(REPORT_DIR / f"{target}_confusion_matrix.png", dpi=150)
        plt.close()

        print(f"Accuracy: {metrics_summary[target]['accuracy']:.4f}")
        print(metrics_summary[target]["classification_report"])

        # Hyperparameter tuning on the sentiment task, as required in the brief.
        if target == "sentiment":
            print("\nRunning a small GridSearchCV for sentiment (may take a few minutes)...")
            tuning_pipe = Pipeline([
                ("tfidf", TfidfVectorizer(stop_words="english")),
                ("classifier", LogisticRegression(
                    max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE
                ))
            ])
            params = {
                "tfidf__max_features": [3000, 5000],
                "classifier__C": [0.5, 1.0]
            }
            search = GridSearchCV(
                tuning_pipe, params, cv=3, scoring="f1_macro", n_jobs=-1, verbose=1
            )
            search.fit(X_train, y_train)
            joblib.dump(search.best_estimator_, MODEL_DIR / "sentiment_tuned_model.pkl")
            metrics_summary["sentiment_grid_search"] = {
                "best_params": search.best_params_,
                "best_cv_macro_f1": float(search.best_score_)
            }
            print("Best tuning parameters:", search.best_params_)
            print("Best CV macro F1:", round(search.best_score_, 4))

    # ANN for priority prediction. Use train-only TF-IDF fitting.
    print(f"\n{'='*60}\nTraining Keras ANN for priority")
    y = df["priority"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    ann_vectorizer = TfidfVectorizer(
        max_features=1000, stop_words="english", ngram_range=(1, 2)
    )
    X_train_vec = ann_vectorizer.fit_transform(X_train).toarray().astype("float32")
    X_test_vec = ann_vectorizer.transform(X_test).toarray().astype("float32")

    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_test_enc = encoder.transform(y_test)

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    ann = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(X_train_vec.shape[1],)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.15),
        tf.keras.layers.Dense(len(encoder.classes_), activation="softmax")
    ])
    ann.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    ann.fit(
        X_train_vec, y_train_enc, epochs=5, batch_size=64,
        validation_split=0.10, verbose=1
    )
    probs = ann.predict(X_test_vec, verbose=0)
    ann_pred = probs.argmax(axis=1)
    ann_report = classification_report(
        y_test_enc, ann_pred, target_names=encoder.classes_, zero_division=0
    )
    ann_accuracy = float(accuracy_score(y_test_enc, ann_pred))
    print("\nANN Priority Accuracy:", round(ann_accuracy, 4))
    print(ann_report)

    ann.save(MODEL_DIR / "priority_ann.keras")
    joblib.dump(ann_vectorizer, MODEL_DIR / "priority_tfidf.pkl")
    joblib.dump(encoder, MODEL_DIR / "priority_encoder.pkl")
    with open(REPORT_DIR / "priority_ann_classification_report.txt", "w", encoding="utf-8") as f:
        f.write(ann_report)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_test_enc, ann_pred, display_labels=encoder.classes_,
        xticks_rotation="vertical", cmap="Blues", colorbar=False
    )
    disp.ax_.set_title("ANN Confusion Matrix: priority")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "priority_ann_confusion_matrix.png", dpi=150)
    plt.close()

    with open(REPORT_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print("\nTraining complete.")
    print(f"Saved models in: {MODEL_DIR}")
    print(f"Saved reports and charts in: {REPORT_DIR}")
    print("Note: the app uses the ANN for priority when its files are present.")

if __name__ == "__main__":
    main()
