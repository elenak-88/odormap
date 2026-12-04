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


# Predict test for ONE MOLECULE!!!!!
import numpy as np
import pandas as pd
from rdkit import Chem

from odormap.models import predict_proba_df
from odormap.preprocessing import add_morgan_fp, get_odor_labels


def is_gnn(model): #Used in predict function
    """True if the model is the Keras GNN (2 inputs: atoms + adjacency)."""
    return hasattr(model, "inputs") and len(model.inputs) == 2


def predict(model, smiles: str, threshold=0.2, top_n_odors: int = 3):
    """Predict the odors of one molecule (SMILES), sorted by probability.

    Works with the DNN, the RF (Morgan fingerprints) and the GNN (molecular graph).
    threshold: a single float, or a pd.Series with one threshold per odor.
    If no odor exceeds the threshold, returns the top_n_odors most probable odors.
    """
    """ Utilisation :
    from odormap.predict import predict

    # GNN, single threshold
    predict(gnn_model, "COc1cc(C=O)ccc1O")

    # DNN, single threshold
    predict(dnn_model, "COc1cc(C=O)ccc1O", threshold=0.3)

    # GNN, one threshold per odor (computed on the validation set)
    predict(gnn_model, "CCCCCC=CC(=O)O", threshold=thresholds)"""

    labels = get_odor_labels()

    # 1. Check the SMILES
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}. Please enter a valid SMILES string (e.g. CCO for ethanol).")

    # 2. Build the model input
    if is_gnn(model):
        max_atoms = model.inputs[0].shape[1]
        if mol.GetNumAtoms() > max_atoms:
            raise ValueError(f"Molecule too large: {mol.GetNumAtoms()} atoms (max {max_atoms}).")
        X = pd.Series([smiles])                                          # GNN: SMILES
    else:
        X = add_morgan_fp(pd.DataFrame({"nonStereoSMILES": [smiles]}))["morgan"]  # DNN / RF: fingerprint

    # 3. Probabilities for the 138 odors
    y_ref = pd.DataFrame(columns=labels, index=[0])   # only used for index and column names
    proba = predict_proba_df(model, X, y_ref).iloc[0]

    # 4. Keep odors above the threshold (single value or one per odor)
    if isinstance(threshold, pd.Series):
        threshold = threshold[proba.index]
    odors = proba[proba >= threshold].sort_values(ascending=False)
    if odors.empty:
        odors = proba.sort_values(ascending=False).head(top_n_odors)

    return {
        "smiles": smiles,
        "status": "predicted",
        "odors": list(odors.index),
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
