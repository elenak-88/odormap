"""LangChain tools used by the OdorMap agent."""

import os
from typing import Literal

import joblib
import pandas as pd
import requests
from langchain.tools import tool

from odormap.predict import predict
from odormap.preprocessing import get_odor_labels, name_to_smiles

# Paths built from this file's location (works from notebooks, API and terminal)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_PATH = os.path.join(ROOT, "DATA", "full_data_with_name.csv")
MODEL_PATH = os.path.join(ROOT, "models", "dnn_model.joblib")

ODOR_LABELS = get_odor_labels()
OdorLabel = Literal[tuple(ODOR_LABELS)]

raw_data_with_name = pd.read_csv(DATA_PATH)
dnn_model = joblib.load(MODEL_PATH)


def _search_by_odors(smells, top_k=5, exclude_smiles=None):
    """Return the names of the dataset molecules whose odors best match `smells` (Jaccard score)."""
    df = raw_data_with_name
    odors = df[ODOR_LABELS] > 0

    smells = [s for s in dict.fromkeys(s.strip().lower() for s in smells) if s in ODOR_LABELS]
    if not smells:
        return []

    matches = odors[smells].sum(axis=1)
    total = odors.sum(axis=1) + len(smells) - matches     # size of the union of both odor sets

    results = df[["name", "nonStereoSMILES"]].copy()
    results["score"] = matches / total.clip(lower=1)
    results = results[matches > 0]
    if exclude_smiles is not None:
        results = results[results["nonStereoSMILES"] != exclude_smiles]

    return results.sort_values("score", ascending=False).head(top_k)["name"].tolist()


@tool(parse_docstring=True)
def find_molecules_from_smells(smells: list[OdorLabel]):
    """Return the top 5 known molecules whose odors best match the requested odor descriptors.

    Args:
        smells: List of odor descriptors, each chosen from the allowed odor labels,
            e.g. ["apple", "fruity"]. Translate any other smell word into the closest
            allowed label (e.g. "lemony" -> "lemon").
    """
    return _search_by_odors(smells, top_k=5)


@tool(parse_docstring=True)
def smiles_to_name(string: str):
    """Look up a molecule's PubChem name from its SMILES. Works for any molecule, not only odorants.

    Args:
        string: The molecule's SMILES string.
    """
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title/TXT"
    try:
        response = requests.get(url, params={"smiles": string}, timeout=10)
        response.raise_for_status()
    except requests.RequestException:
        return "Name not found on PubChem."
    return response.text.strip().splitlines()[0]


@tool(parse_docstring=True)
def similar_molecules(string: str):
    """Find up to 5 known molecules that smell similar to the given molecule.

    The odors of the molecule are predicted by the model, then matched against
    the odors of the known molecules.

    Args:
        string: The molecule's SMILES string.
    """
    try:
        predicted = predict(model=dnn_model, smiles=string, threshold=0.2)["odors"]
    except ValueError as e:
        return str(e)
    return _search_by_odors(predicted, top_k=5, exclude_smiles=string)


@tool(parse_docstring=True)
def find_odors_from_smiles(string: str):
    """Predict the most likely odor descriptors of a molecule from its SMILES, using the DNN model.

    Args:
        string: The molecule's SMILES string.
    """
    try:
        return predict(model=dnn_model, smiles=string, threshold=0.2)
    except ValueError as e:
        return str(e)


@tool(parse_docstring=True)
def find_odors_from_molecule_name(string: str):
    """Predict the most likely odor descriptors of a molecule from its name, using the DNN model.

    Args:
        string: The molecule's name (e.g. "vanillin").
    """
    smiles = name_to_smiles(string)
    if not smiles:
        return f"Could not find a SMILES for '{string}'."
    try:
        return predict(model=dnn_model, smiles=smiles, threshold=0.2)
    except ValueError as e:
        return str(e)
