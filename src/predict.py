import joblib

THRESHOLD = 0.390305452801264

def predict(X):
    model = joblib.load("models/credit_model.pkl")

    y_prob = model.predict_proba(X)[:,1]
    y_pred = (y_prob >= THRESHOLD).astype(int)

    return y_pred, y_prob