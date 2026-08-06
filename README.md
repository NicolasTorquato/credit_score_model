# Credit Score Prediction using Machine Learning

## Overview

This project predicts whether a customer is likely to default on a loan using the German Credit Dataset.

The solution was developed using **Logistic Regression** and includes a complete machine learning pipeline, from preprocessing to interactive predictions.

---


### Pipeline

![Pipeline](images/pipeline.png)


## Features

- Data loading
- Exploratory Data Analysis (EDA)
- Data preprocessing
- One-Hot Encoding
- Logistic Regression model
- Threshold optimization
- Model persistence using Joblib
- Interactive prediction via terminal

---

## Dataset

- German Credit Dataset
- 1000 clients
- Binary classification

---


### Predictions

![Prediction_1](images/prediction1.png)

![Prediction_2](images/prediction2.png)


## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib

---

## Model Performance

| Metric | Score |
|---------|------:|
| Precision | 0.648 |
| Recall | 0.761 |
| F1-score | 0.700 |
| ROC-AUC | 0.850 |

### Confusion Matrix

```
[[85 19]
 [11 35]]
```

---

## Project Structure

```text
credit_score_model/
│
├── data/
│   └── raw/
│       └── german.data
│
├── models/
│   ├── credit_model.pkl
│   └── model_columns.pkl
│
├── src/
│   ├── load_data.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── predict.py
│   ├── input_predict.py
│   ├── eda.py
│   └── main.py
│
├── requirements.txt
└── README.md
```

---


### Performance

![Performance](images/performance.png)


## Installation

```bash
git clone <repository>

cd credit_score_model

pip install -r requirements.txt
```


## Usage

Train the model:

```bash
python src/train.py
```

Run an interactive prediction:

```bash
python src/input_predict.py
```

## License

This project is available under the MIT License.