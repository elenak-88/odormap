"""
FastAPI application for OdorMap project.
"""
import os

import pandas as pd
import joblib
import json
import plotly.io as pio
from fastapi import FastAPI
from fastapi.responses import Response
## import necessery functions from src.odormap (load_model, predict...)
from odormap.predict import predict, predict_similar_molecules
from odormap.agent import odor_map_agent, baseline_agent
from odormap.molecule_card import molecule_card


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

# The function bellow returns the JSON of the figure.
@app.get("/predict_similar")
def predict_similar(SMILE_mol: str):
    fig, list_molecules = predict_similar_molecules(model, SMILE_mol)
    return {
        "figure": json.loads(pio.to_json(fig)),
        "closest_molecules": list_molecules,
    }

@app.get("/odor_map_agent")
def query_odor_map_agent(query: str):
    response = odor_map_agent.invoke({"messages": query})
    return response

@app.get("/base_line_agent")
def query_base_line_agent(query: str):
    response = baseline_agent.invoke({"messages": query})
    return response


@app.get("/molecule_card")
def get_molecule_card(SMILE_mol: str):
    return molecule_card(app.state.model, SMILE_mol)
