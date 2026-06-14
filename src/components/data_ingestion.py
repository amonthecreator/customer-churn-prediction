import os
import sys
from src.exception import CustomException
from src.logger import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from src.components.model_trainer import ModelTrainer
from src.components.data_transformation import DataTransformation

# 1. Define the Paths (Where do we save the outputs?)
@dataclass
class DataIngestionConfig:
    train_data_path: str = os.path.join('artifacts', "train.csv")
    test_data_path: str = os.path.join('artifacts', "test.csv")
    raw_data_path: str = os.path.join('artifacts', "data.csv")

# 2. Define the Ingestion Process
class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):
        logging.info("Entered the data ingestion method or component")
        try:
            # Read the dataset from the 'data' folder you created earlier
            # If your path is slightly different, adjust 'data/telco_churn.csv' below
            df = pd.read_csv('data/telco_churn.csv')
            logging.info('Read the dataset as dataframe')

            # Create the 'artifacts' folder if it doesn't exist
            os.makedirs(os.path.dirname(self.ingestion_config.train_data_path), exist_ok=True)

            # Save a copy of the raw data to artifacts
            df.to_csv(self.ingestion_config.raw_data_path, index=False, header=True)

            logging.info("Train/Test split initiated")
            # Splitting the data (80/20) just like you did in your notebook
            train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

            # Save the training and testing sets into artifacts
            train_set.to_csv(self.ingestion_config.train_data_path, index=False, header=True)
            test_set.to_csv(self.ingestion_config.test_data_path, index=False, header=True)

            logging.info("Ingestion of the data is completed")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )
        except Exception as e:
            # If anything fails, pass it to our custom exception handler
            raise CustomException(e, sys)

# 3. Test the script directly
if __name__=="__main__":
    # 1. Run Ingestion
    obj = DataIngestion()
    train_data, test_data = obj.initiate_data_ingestion()

    # 2. Run Transformation
    data_transformation = DataTransformation()
    train_arr, test_arr, _ = data_transformation.initiate_data_transformation(train_data, test_data)

    # 3. Run Model Trainer
    model_trainer = ModelTrainer()
    best_model_name, best_score = model_trainer.initiate_model_trainer(train_arr, test_arr)
    
    print(f"\n=======================================================")
    print(f"PIPELINE COMPLETE!")
    print(f"Winning Model: {best_model_name}")
    print(f"F1 Score: {best_score:.4f}")
    print(f"Check your artifacts folder for model.pkl!")
    print(f"=======================================================\n")