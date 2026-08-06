from preprocessing import preprocess
from sklearn.linear_model import LogisticRegression
import joblib

THRESHOLD = 0.390305452801264

def train():
    X_train, X_test, y_train, y_test = preprocess()

    model = LogisticRegression(max_iter=10000)
    
    model.fit(X_train, y_train)

    joblib.dump(model, "models/credit_model.pkl")
    joblib.dump(X_train.columns.tolist(), "models/model_columns.pkl")

    return model

if __name__ == "__main__":
    train()
    print("Model saved successfully!")