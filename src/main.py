from train import train
from eda import eda

def main():
    print("German Credit Risk Prediction")
    print("-" * 35)

    eda()

    train()

    print("\nModel trained and saved sucessfully!")

if __name__ == "__main__":
    main()