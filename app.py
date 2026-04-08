from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel

# Load model
model = joblib.load("model.pkl")

app = FastAPI()

# Input schema
class House(BaseModel):
    area: float
    bedrooms: int
    bathrooms: int

@app.get("/")
def home():
    return {"message": "House Price Prediction API"}

@app.post("/predict")
def predict(data: House):
    features = np.array([[data.area, data.bedrooms, data.bathrooms]])
    prediction = model.predict(features)
    return {"price": prediction[0]}

from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)