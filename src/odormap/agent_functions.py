from langchain.tools import tool
import pandas as pd
import numpy as np
from typing import Literal
import requests
import joblib
from odormap.predict import predict
from odormap.preprocessing import name_to_smiles, get_odor_labels
from odormap.molecule_card import molecule_card
import json


raw_data_with_name = pd.read_csv("DATA/full_data_with_name.csv")



gnn_model = joblib.load("models/gnn_model.joblib")


odor_columns = get_odor_labels()
Odor = Literal[*odor_columns]


@tool(parse_docstring=True)
def find_molecules_from_smells(smells: list[Odor] = []):

    """Find molecules matching the user's odor description.

    Args:
        smells: Copy each list item exactly from the allowed odor labels.
            For "green apple", pass ["green", "apple"].
            For "fruity green apple", pass ["fruity", "green", "apple"].
            Keep "black currant" together because it is an allowed label.
    """

    df = raw_data_with_name

    odors = df[odor_columns] > 0
    parsed_smells = []

    for smell in smells:
        smell = " ".join(smell.lower().split())

        if smell in odor_columns:
            parsed_smells.append(smell)
        else:
            words = smell.split()
            if not words or any(word not in odor_columns for word in words):
                return []
            parsed_smells.extend(words)

    smells = list(dict.fromkeys(parsed_smells))

    matches = odors[smells].sum(axis=1)

    total = odors.sum(axis=1) + len(smells) - matches

    results = df[["name", "nonStereoSMILES", "descriptors"]].copy()
    results["score"] = matches / total.clip(lower=1)

    results = results[matches > 0]
    results = results.sort_values("score", ascending=False)

    top5=[]

    for i in results.head(5)["name"]:
        top5.append(i)

    return top5



@tool(parse_docstring=True)
def smiles_to_name(smiles: str):
    """Look up a molecule's PubChem title from its SMILES structure.
    DOESN'T NEED TO BE AN ODOR MOLCULE!

    Args:
        smiles: The molecule's SMILES string.

    Returns:
        the name or title of the molecule from it's SMILES structure.
    """

    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title/TXT"

    response = requests.get(url, params={"smiles":smiles})

    return (str(response.content)[2:-3])


def get_similar_molecules(smiles: str):
    url = "https://odor-map-api-1034826140933.europe-west1.run.app/predict_similar"

    response = requests.get(url, params={"SMILE_mol": smiles}, timeout=120)
    response.raise_for_status()
    result = response.json()

    return json.dumps(result["closest_molecules"]), result["figure"]


@tool(response_format="content_and_artifact")
def similar_molecules_from_smiles(smiles: str):
    """Find molecules with similar predicted odors using a SMILES string."""
    return get_similar_molecules(smiles)


@tool(response_format="content_and_artifact")
def similar_molecules_from_name(name: str):
    """Find molecules with similar predicted odors using a molecule name."""
    smiles = name_to_smiles(name)
    return get_similar_molecules(smiles)


@tool(parse_docstring=True)
def find_odors_from_smiles(smiles:str):

    """Predict the five most likely odor descriptors for a molecule using the DNN model.
    and returns the name of the molecule in case.

    Args:
        smiles: A SMILES structure
    """
    predictions = predict(model=gnn_model, smiles=smiles, threshold= 0.2)
    name  = smiles_to_name.invoke({"smiles": smiles})

    return {"odors": predictions, "molecule_name": name}

@tool(parse_docstring=True)
def find_odors_from_molecule_name(name:str):
    """Predict the five most likely odor descriptors for a molecule using the DNN model.

    Args:
        name: A name of the molecule.
    """
    smiles = name_to_smiles(name)

    predictions = predict(model=gnn_model, smiles=smiles, threshold= 0.2)

    return predictions

@tool(response_format="content_and_artifact")
def find_all(string: str, input_type: Literal["name", "smiles"] = "name"):
    """Get a molecule's name, SMILES, predicted odors, and closest odor neighbors.

    Use this when the user asks for multiple details about one molecule.
    Set input_type to 'name' for a molecule name or 'smiles' for a SMILES string.
    """
    string = string.strip()

    if input_type == "name":
        name = string
        smiles = name_to_smiles(name)
        if not smiles:
            return f"Could not find a SMILES structure for {name}.", None
        smiles = smiles.strip()
    else:
        smiles = string
        name = smiles_to_name.invoke({"smiles": smiles})

    predictions = predict(model=gnn_model, smiles=smiles, threshold=0.2)

    neighbors_json, figure = get_similar_molecules(smiles)
    neighbors = json.loads(neighbors_json)

    closest = []
    for molecule in neighbors:
        if molecule.strip().casefold() != name.strip().casefold():
            closest.append(molecule)

    result = {
        "name": name,
        "smiles": smiles,
        "predicted_odors": predictions["odors"],
        "closest_molecules": closest[:5],
    }

    return json.dumps(result), figure


@tool(response_format="content_and_artifact")
def show_molecule_card(value: str, input_type: Literal["name", "smiles"] = "name"):
    """Open the website molecule card for a molecule given by name or SMILES.

    Use this for questions about a specific molecule's structure or odor.
    Pass the name or SMILES exactly as the user supplied it.
    """

    value = value.strip()

    if input_type == "name":
        smiles = name_to_smiles(value)
    else :
        smiles = value
    if not smiles :
        return f"Could not resolve a structure for {value}.", None

    card = molecule_card(gnn_model, smiles.strip())

    summary = {
        "name": card["name"],
        "smiles": card["smiles"],
        "status": card["status"],
        "recorded_odors": card["real_odors"],
        "predicted_odors": card["odors"],
    }

    return json.dumps(summary), card
