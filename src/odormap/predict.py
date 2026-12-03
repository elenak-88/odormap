"""
This module loads a trained machine learning model and makes predictions on new data.
"""
#from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from odormap.models import predict_proba_df
from odormap.preprocessing import add_morgan_fp, get_odor_labels

MODEL_PATH = "models/dnn.joblib" #remplacer par le nom du fichier

# set_config(transform_output="pandas")

def load_model(model_path=MODEL_PATH):
    """Load a trained model from the specified file path."""
    # if not Path(model_path).exists():
    #     raise FileNotFoundError(f"Modèle introuvable : {model_path}")
    model_data = joblib.load(model_path)
    return model_data["model"], model_data["labels"]


def predict(model, smiles: str, threshold: float = 0.2):
    """Odor prediction (proba > seuil) for molecule SMILES, sorted by probability."""
    # Function uses "predict_proba_df" from odormap/models.py
    # Function uses "add_morgan_fp"  from odormap.preprocessing.py

    labels = get_odor_labels()

    row = add_morgan_fp(pd.DataFrame({"nonStereoSMILES": [smiles]}))
    if row.empty:
        raise ValueError(f"SMILES invalide : {smiles}")

    X = np.stack(row["morgan"].values)
    y_ref = pd.DataFrame(columns=labels, index=row.index)   # sert seulement d'index et de noms de colonnes
    proba = predict_proba_df(model, X, y_ref).iloc[0]

    odors = proba[proba > threshold].sort_values(ascending=False)
    return {
        "smiles": smiles,
        "status": "prédite",
        "odors": [{"odor": name, "proba": round(float(p), 3)} for name, p in odors.items()],
    }

if __name__ == "__main__":
    model = load_model()
    labels = get_odor_labels()
    print(predict(model, "COc1cc(C=O)ccc1O"))   # vanilline
    # smiles = input("SMILES : ")
    # print(predict(model, labels, smiles))
