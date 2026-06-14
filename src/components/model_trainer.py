import os
import sys
from dataclasses import dataclass

from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

# 1. Define where to save the trained model
@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            logging.info("Splitting transformed data into X and y")
            # The last column is our target ('Churn'), everything else is features
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            # Dictionary of the models you used in your notebook
            models = {
                "Logistic Regression": LogisticRegression(),
                "Random Forest": RandomForestClassifier(),
                "XGBoost": XGBClassifier()
            }

            model_report = {}
            
            # Train and evaluate each model
            logging.info("Training models and calculating F1 Scores...")
            for name, model in models.items():
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                score = f1_score(y_test, y_pred)
                model_report[name] = score
                logging.info(f"{name} F1 Score: {score:.4f}")

            # Find the best model based on the F1 score
            best_model_score = max(sorted(model_report.values()))
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

            if best_model_score < 0.6:
                raise CustomException("No acceptable model found (Score < 0.6)")
            
            logging.info(f"Best Model Found: {best_model_name} with F1: {best_model_score:.4f}")

            # Save the winning model to the artifacts folder
            logging.info("Saving best model object.")
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            return best_model_name, best_model_score
            
        except Exception as e:
            raise CustomException(e, sys)