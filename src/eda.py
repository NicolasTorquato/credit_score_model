from load_data import load_dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    precision_recall_curve,
)
from sklearn.linear_model import LogisticRegression
import pandas as pd
import numpy as np


def eda():
    # importing the dataset
    df = load_dataset()

    # analysing the default dataset
    print(df.info())
    print("Missing Values:")
    print(df.isnull().sum())
    print("Duplicates:")
    print(df.duplicated().sum())
    print(df.describe())

    # training and testing the initial model
    X = df.drop(columns=["target"])
    y = df["target"]

    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    model = LogisticRegression(max_iter=10000).fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.390305452801264).astype(int)

    # printing the scores

    print(f"Precision: {precision_score(y_test, y_pred)}")
    print(f"Recall: {recall_score(y_test, y_pred)}")
    print(f"F1: {f1_score(y_test, y_pred)}")
    print(f"ROC-AUC: {roc_auc_score(y_test, y_prob)}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")

    # finding the best threshold

    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-9)

    best = np.argmax(f1)

    print(f"Best Threshold: {thresholds[best]}")
    print(f"Best F1: {f1[best]}")

if __name__ == "__main__":
    eda()