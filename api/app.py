"""
FastAPI application for OdorMap project.
"""
import os

import pandas as pd
import joblib
from fastapi import FastAPI
## import necessery functions from src.odormap (load_model, predict...)
from odormap.predict import predict


# FastAPI instance
app = FastAPI()

## Model to load
MODEL_PATH = "models/dnn_model.joblib"
model = joblib.load(MODEL_PATH)

# Root endpoint
@app.get("/")
def root():
    """Root endpoint returning a greeting."""
    return {"greeting": "Hello OdorMap friend! \U0001F44D"}


# Dummy endpoint
@app.get("/dummy")
def dummy(number: int):
    """Dummy endpoint that returns the square of the input number."""
    return {"result": number ** 2}


@app.get("/predict_odor")
def predict_odor(SMILE_mol: str):
    y_pred = predict(model, SMILE_mol)
    return {"prediction": y_pred}
