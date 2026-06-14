# 📉 Telecom Customer Churn Prediction: End-to-End Machine Learning Pipeline

## 📖 Overview
Customer churn is a critical metric for subscription-based businesses. This project is a complete, end-to-end Machine Learning pipeline designed to predict whether a telecommunications customer is at risk of churning. 

Instead of a standard Jupyter Notebook, this project is built using a **modular, production-ready architecture** featuring custom exception handling, execution logging, and an interactive Flask web application for real-time predictions.

## 🚀 Key Features
* **Modular Codebase:** Structured as a custom Python package (`src`) for scalability and easy deployment.
* **Robust Preprocessing:** Automated pipeline handling missing values, scaling, and categorical encoding.
* **Imbalanced Data Handling:** Utilized **SMOTE** (Synthetic Minority Over-sampling Technique) to ensure the model accurately captures the minority churn class.
* **Algorithm Evaluation:** Trained and evaluated Logistic Regression, Random Forest, and XGBoost to find the optimal F1-score.
* **Web Deployment:** A clean, user-friendly HTML/Bootstrap interface powered by **Flask**, allowing users to input customer demographics and instantly receive a churn risk assessment.

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Data Manipulation:** Pandas, NumPy
* **Machine Learning:** Scikit-Learn, XGBoost, Imbalanced-Learn (SMOTE)
* **Web Framework:** Flask
* **Frontend:** HTML5, CSS3, Bootstrap 5

## 📁 Project Architecture
```text
customer-churn-prediction/
│
├── artifacts/              # Contains preprocessor.pkl and model.pkl
├── data/                   # Raw dataset (Telco Churn)
├── logs/                   # Execution logs for debugging
├── notebook/               # Exploratory Data Analysis (.ipynb)
├── src/                    # Core application code
│   ├── components/         # Modular ML stages (Ingestion, Transformation, Trainer)
│   ├── pipeline/           # Prediction pipeline bridging backend and frontend
│   ├── exception.py        # Custom error tracking
│   ├── logger.py           # System activity logging
│   └── utils.py            # Helper functions for saving/loading objects
│
├── templates/              # HTML files for Flask (home.html)
├── app.py                  # Flask application entry point
├── requirements.txt        # Core dependencies
└── setup.py                # Builds the 'src' folder as a local package
