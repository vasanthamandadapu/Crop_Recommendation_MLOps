from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI()

model = joblib.load("models/best_crop_model.pkl")

class CropInput(BaseModel):
    n: float
    p: float
    k: float
    temperature: float
    humidity: float
    ph: float
    rainfall: float

@app.get("/")
def home():
    return {"message": "Crop Recommendation API"}

@app.post("/predict")
def predict(data: CropInput):

    df = pd.DataFrame([data.model_dump()])

    prediction = model.predict(df)

    return {
        "recommended_crop": str(prediction[0])
    }