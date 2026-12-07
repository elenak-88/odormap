"""
FastAPI application for OdorMap project.
"""
import os

import pandas as pd
import joblib
import plotly.io as pio
from fastapi import FastAPI
from fastapi.responses import Response
## import necessery functions from src.odormap (load_model, predict...)
from odormap.predict import predict, predict_similar_molecules
from odormap.agent import odor_map_agent, baseline_agent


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

# The function bellow returns the JSON of the figure. To use in Streamlit:
# const res = await fetch("/predict_similar");
# const fig = await res.json();
# Plotly.newPlot("mon-div", fig.data, fig.layout);
@app.get("/predict_similar")
def predict_similar(SMILE_mol: str):
    fig = predict_similar_molecules(model, SMILE_mol)
    return {"figure": Response(content=pio.to_json(fig), media_type="application/json")}

@app.get("/odor_map_agent")
def query_odor_map_agent(query: str):
    response = odor_map_agent.invoke({"messages": query})
    return response

@app.get("/base_line_agent")
def query_base_line_agent(query: str):
    response = baseline_agent.invoke({"messages": query})
    return response
