"""
This module loads a trained machine learning model and makes predictions on new data.
"""
#from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from odormap.models import predict_proba_df
from odormap.preprocessing import add_morgan_fp, get_odor_labels
from odormap.odor_map import plot_odor_neighboors_on_odor_map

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



def predict_neighbors(model, smile):
    "Transfrom smile to odor and then find similar molecules"

    labels = get_odor_labels()

    odor_dict = predict(model, smile)
    odors_list = odor_dict["odors"] # [{"odor": name, "proba": round(float(p), 3)} for name, p in odors.items()]

    # list non zero indexes of odors descriptors
    odors_found = [[labels.index(odor), proba] for odor, proba in zip(pd.DataFrame(odors_list)["odor"], pd.DataFrame(odors_list)["proba"])]

    # set odor vector
    odor = np.zeros(len(labels))

    for odor_found in odors_found:
        odor[odor_found[0]] = 1 # binary vector, possible de change to proba weight: odor_found[1]

    # plot results
    fig = plot_odor_neighboors_on_odor_map(odor, dimension=2, reducer_type="UMAP")

    return fig

if __name__ == "__main__":
    model = load_model()
    labels = get_odor_labels()
    print(predict(model, "COc1cc(C=O)ccc1O"))   # vanilline
    # smiles = input("SMILES : ")
    # print(predict(model, labels, smiles))
