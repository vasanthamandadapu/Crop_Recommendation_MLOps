from prefect import flow, task
import pandas as pd
import subprocess
import os

@task
def load_data():
    df = pd.read_csv(
        "dataset/set5_crop_recommendation.csv"
    )
    print("Data Loaded:", df.shape)
    return df

@task
def preprocess(df):
    df = df.drop_duplicates()
    print("Preprocessing Completed")
    return df

@task
def train(df):
    # Save cleaned dataset
    df.to_csv("dataset/cleaned.csv", index=False)

    # Execute training
    subprocess.run(["python", "train.py"], check=True)

    print("Training Completed")

@task
def evaluate():
    if os.path.exists("models/best_crop_model.pkl"):
        print("Model Evaluation Completed")
    else:
        raise Exception("Model not found")

@flow
def crop_pipeline():
    df = load_data()
    df = preprocess(df)
    train(df)
    evaluate()

crop_pipeline()