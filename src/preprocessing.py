from load_data import load_dataset
from sklearn.model_selection import train_test_split
import pandas as pd

def preprocess():
    df = load_dataset()

    q1 = df['credit_amount'].quantile(0.25)
    q3 = df['credit_amount'].quantile(0.75)

    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    df['credit_amount'] = df['credit_amount'].clip(lower=lower, upper=upper)

    X = df.drop(columns=['target'])
    y = df['target']

    X = pd.get_dummies(X, drop_first=True)
# 
    return train_test_split(X, y, test_size=0.15, random_state=42)
# 