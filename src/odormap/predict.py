"""
This module loads a trained machine learning model and makes predictions on new data.
"""
#from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from odormap.models import predict_proba_df
from odormap.preprocessing import add_morgan_fp, get_odor_labels
from odormap.odor_map import plot_odor_neighbors_on_odor_map, plot_odor_neighbors_on_GNN_map, plot_odor_neighbors_on_RNN_map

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



def predict_similar_molecules(model, smile):
    "Transfrom smile to odor and then find similar molecules"

    labels = get_odor_labels()

    odor_dict = predict(model, smile)
    odors_list = odor_dict["odors"]

    # list non zero indexes of odors descriptors
    odors_index_descriptor = [labels.index(odor) for odor in odors_list]

    # set odor vector
    odor = np.zeros(len(labels))
    # descriptors found are 1
    odor[odors_index_descriptor] = 1

    # plot results
    fig, molecules_list = plot_odor_neighbors_on_odor_map(odor, dimension=2, reducer_type="UMAP")

    return fig, list(molecules_list)

def predict_similar_molecules_GNN(model, smile):
    "Transfrom smile to odor and then find similar molecules"

    labels = get_odor_labels()

    odor_dict = predict(model, smile)
    odors_list = odor_dict["odors"]

    # list non zero indexes of odors descriptors
    odors_index_descriptor = [labels.index(odor) for odor in odors_list]

    # set odor vector
    odor = np.zeros(len(labels))
    # descriptors found are 1
    odor[odors_index_descriptor] = 1

    # plot results
    fig, molecules_list = plot_odor_neighbors_on_GNN_map(odor, dimension=2, reducer_type="PCA")

    return fig, list(molecules_list)


def predict_similar_molecules(model, smile):
    "Transfrom smile to odor and then find similar molecules"

    labels = get_odor_labels()

    odor_dict = predict(model, smile)
    odors_list = odor_dict["odors"]

    # list non zero indexes of odors descriptors
    odors_index_descriptor = [labels.index(odor) for odor in odors_list]

    # set odor vector
    odor = np.zeros(len(labels))
    # descriptors found are 1
    odor[odors_index_descriptor] = 1

    # plot results
    fig, molecules_list = plot_odor_neighbors_on_odor_map(odor, dimension=2, reducer_type="UMAP")

    return fig, list(molecules_list)



if __name__ == "__main__":
    model = load_model()
    labels = get_odor_labels()
    print(predict(model, "COc1cc(C=O)ccc1O"))   # vanilline
    # smiles = input("SMILES : ")
    # print(predict(model, labels, smiles))
