# 🛡️ FraudShield
### Intelligent Credit Card Fraud Detection System

FraudShield is a machine learning-based application designed to identify potentially fraudulent credit card transactions. It uses multiple classification algorithms to analyze transaction patterns and predict the probability of fraudulent activity.

The application integrates a trained machine learning pipeline with an interactive Streamlit dashboard, allowing users to upload transaction data, adjust fraud detection thresholds, inspect predictions, and download scored results.

---

## 🚀 Features

- **Multiple ML Models:** Logistic Regression, Random Forest, and XGBoost.
- **Exploratory Data Analysis:** Analyze transaction distributions, correlations, and class imbalance.
- **Imbalanced Data Handling:** SMOTE (Synthetic Minority Over-sampling Technique).
- **Cross-Validation:** Stratified K-Fold cross-validation for model comparison.
- **Model Evaluation:** Confusion Matrix, ROC-AUC, PR-AUC, Precision, Recall, and F1-score.
- **Adjustable Classification Threshold:** Customize the probability threshold for flagging suspicious transactions.
- **Interactive Dashboard:** Upload CSV files and inspect transaction predictions.
- **Prediction Export:** Download scored transaction data as CSV.
- **Reusable ML Pipeline:** Save and load the complete trained pipeline using Joblib.

## 🧰 Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost |
| Imbalanced Learning | Imbalanced-learn, SMOTE |
| Model Serialization | Joblib |
| Web Application | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |

## 📊 Machine Learning Workflow

1. Dataset collection and exploration.
2. Data preprocessing and feature analysis.
3. Handling class imbalance using SMOTE.
4. Splitting data into training and testing sets.
5. Building classification pipelines.
6. Comparing models using stratified cross-validation.
7. Selecting the best-performing model.
8. Training the selected pipeline on the full training set.
9. Evaluating the model on the test dataset.
10. Integrating the trained model into Streamlit.

## 🤖 Model Comparison

The following results were obtained using 3-fold stratified cross-validation with Average Precision scoring.

| Model | Mean PR-AUC |
|---|---:|
| Logistic Regression | 0.7547 |
| Random Forest | **0.8124** |
| XGBoost | 0.7788 |

Random Forest achieved the highest mean PR-AUC among the evaluated models and was selected for further evaluation.

## 📈 Random Forest Evaluation

Test-set evaluation results:

| Metric | Score |
|---|---:|
| ROC-AUC | 0.9748 |
| PR-AUC (Average Precision) | 0.8313 |
| Fraud Precision | 0.57 |
| Fraud Recall | 0.86 |
| Fraud F1-score | 0.69 |

### Confusion Matrix

| | Predicted Legit | Predicted Fraud |
|---|---:|---:|
| Actual Legit | 56,801 | 63 |
| Actual Fraud | 14 | 84 |

The model identified 84 out of 98 fraudulent transactions in the test set, while missing 14 fraudulent transactions.

The adjustable classification threshold allows users to explore the trade-off between detecting more fraudulent transactions and reducing false-positive alerts.

*Note: These results represent the evaluated model and threshold. Performance may vary with different data splits and threshold settings.*

## 🖥️ Application

The Streamlit application provides:

- CSV transaction upload.
- Adjustable fraud probability threshold.
- Transaction analysis dashboard.
- Fraud probability for each transaction.
- Flagged and non-flagged transaction summaries.
- Downloadable prediction results.

## 📁 Project Structure

```text
FraudShield/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── data/
│   └── sample/
│       └── sample.csv
│
├── model/
│   └── fraud_pipeline.joblib
│
├── notebooks/
│   └── Credit_Card_Fraud_Detection.ipynb
│
├── .gitignore
├── README.md
└── requirements.txt
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/FraudShield.git
cd FraudShield
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app/app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## 📂 Dataset

This project uses the Credit Card Fraud Detection dataset containing anonymized European credit card transactions.

Dataset characteristics:

- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Fraud percentage: Approximately 0.172%

The dataset is highly imbalanced, making precision-recall evaluation and appropriate sampling strategies important.

The original dataset is not included in this repository. Use the provided sample CSV to test the application.

## 🔮 Future Improvements

- Hyperparameter optimization.
- Advanced feature engineering.
- Improved fraud detection threshold selection.
- Model interpretability using SHAP.
- REST API integration using FastAPI.
- Docker-based deployment.
- Cloud deployment and monitoring.

## ⚠️ Disclaimer

FraudShield is an educational machine learning project. Its predictions indicate potentially suspicious transactions and should not be treated as confirmation of fraud. The application is not intended for production financial decisions without further validation, security controls, and operational testing.

## 👨‍💻 Author

Developed as a machine learning and application development project.

**FraudShield – Intelligent Fraud Detection. Smarter Transaction Security.**
