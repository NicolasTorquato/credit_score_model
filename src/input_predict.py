from predict import predict
import pandas as pd
import joblib

# function for inputs
def ask_option(title, options):
    while True:
        print(f"\n{title}\n")
        for key, (description, _) in options.items():
            print(f"{key} - {description}")
        try:
            choice = int(input("\nChoice: "))
            if choice in options:
                return options[choice][1]
            print("\nInvalid option. Please try again.")
        except ValueError:
            print("\nPlease enter a valid number.")




credit_amount = float(input("Credit amount: "))
duration_months = int(input("Duration (Months): "))
age = int(input("Age: "))
existing_credits = int(input("Existing credits: "))

checking_account = ask_option(
    "Checking account status",
    {
        1: ("Negative balance", "A11"), 
        2: ("Balance between 0 and 200", "A12"), 
        3: ("Balance above 200", "A13"), 
        4: ("No checking account", "A14")
    }
)

credit_history = ask_option(
    "Credit history",
    {
        1: ("No previous credit", "A30"), 
        2: ("Previous credits paid correctly", "A31"), 
        3: ("Existing credits paid correctly", "A32"), 
        4: ("Delayed payments", "A33"), 
        5: ("Critical credit history", "A34")
    }
)

savings_account = ask_option(
    "Savings account",
    {
        1: ("Less than 100", "A61"), 
        2: ("100 to 500", "A62"), 
        3: ("500 to 1000", "A63"), 
        4: ("More than 1000", "A64"), 
        5: ("No savings account", "A65")
    }
)

employment_time = ask_option(
    "Employment time",
    {
        1: ("Unemployed", "A71"), 
        2: ("Less than 1 year", "A72"), 
        3: ("1 to 4 years", "A73"), 
        4: ("4 to 7 years", "A74"), 
        5: ("More than 7 years", "A75")
    }
)

housing = ask_option(
    "Housing",
    {
        1: ("Rent", "A151"), 
        2: ("Own home", "A152"), 
        3: ("Free housing", "A153")
    }
)

purpose = ask_option(
    "Purpose",
    {
        1: ("New car", "A40"), 
        2: ("Used car", "A41"), 
        3: ("Furniture", "A42"), 
        4: ("Electronics", "A43"), 
        5: ("Appliances", "A44"), 
        6: ("Repairs", "A45"), 
        7: ("Education", "A46"), 
        8: ("Vacation", "A47"), 
        9: ("Retraining", "A48"), 
        10: ("Business", "A49"),
        11: ("Other", "A410")
    }
)

# client df

client_df = pd.DataFrame([{
    "checking_account_status": checking_account,
    "duration_months": duration_months,
    "credit_history": credit_history,
    "purpose": purpose,
    "credit_amount": credit_amount,
    "savings_account": savings_account,
    "employment_years": employment_time,
    "installment_rate": 2,
    "personal_status_sex": "A93",
    "guarantors": "A101",
    "residence_time": 2,
    "property": "A121",
    "age": age,
    "other_installment_plans": "A143",
    "housing": housing,
    "existing_credits": existing_credits,
    "job": "A173",
    "dependents": 1,
    "telephone": "A191",
    "foreign_worker": "A201"
}])

# df = pd.get_dummies(df)
client_df = pd.get_dummies(client_df)
columns = joblib.load("models/model_columns.pkl")
client_df = client_df.reindex(
    columns=columns,
    fill_value=0
)
# predict with 'y_pred, y_prob = predict(df)'
y_pred, y_prob = predict(client_df)

# show result
risk = y_prob[0]*100
print(f"\nRisk Probability: {risk:.2f}%")
if risk >= 70:
    print("HIGH RISK: Credit Denied")
elif risk >= 40:
    print("MEDIUM RISK: Manual Review")
else:
    print("LOW RISK: Credit Aproved")