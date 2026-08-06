import pandas as pd

columns = [
    "checking_account_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_account",
    "employment_years",
    "installment_rate",
    "personal_status_sex",
    "guarantors",
    "residence_time",
    "property",
    "age",
    "other_installment_plans",
    "housing",
    "existing_credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "target"
]

def load_dataset():

    df = pd.read_csv(
        "data/raw/german.data",
        sep=r"\s+",
        header=None
    )

    df.columns = columns

    df['target'] = df['target'].map({1:0, 2:1})

    return df