"""
FastAPI application for OdorMap project.
"""
import os

import pandas as pd
from fastapi import FastAPI
## import necessery functions from src.odormap (load_model, predict...)


# FastAPI instance
app = FastAPI()

## Model to load - uncomment below and change MODEL_PATH
# MODEL_PATH = "models/pipeline_logreg.joblib"
# model = load_model(MODEL_PATH)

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
