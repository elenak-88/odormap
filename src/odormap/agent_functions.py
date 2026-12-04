from langchain.tools import tool
import pandas as pd
import numpy as np
from typing import Literal
import requests
import joblib
from odormap.predict import predict
from odormap.preprocessing import name_to_smiles

raw_data_with_name = pd.read_csv("DATA/full_data_with_name.csv")



dnn_model = joblib.load("models/dnn_model.joblib")

odor_columns = [
    'alcoholic', 'aldehydic', 'alliaceous', 'almond', 'amber', 'animal',
    'anisic', 'apple', 'apricot', 'aromatic', 'balsamic', 'banana',
    'beefy', 'bergamot', 'berry', 'bitter', 'black currant', 'brandy',
    'burnt', 'buttery', 'cabbage', 'camphoreous', 'caramellic', 'cedar',
    'celery', 'chamomile', 'cheesy', 'cherry', 'chocolate', 'cinnamon',
    'citrus', 'clean', 'clove', 'cocoa', 'coconut', 'coffee',
    'cognac', 'cooked', 'cooling', 'cortex', 'coumarinic', 'creamy',
    'cucumber', 'dairy', 'dry', 'earthy', 'ethereal', 'fatty',
    'fermented', 'fishy', 'floral', 'fresh', 'fruit skin', 'fruity',
    'garlic', 'gassy', 'geranium', 'grape', 'grapefruit', 'grassy',
    'green', 'hawthorn', 'hay', 'hazelnut', 'herbal', 'honey',
    'hyacinth', 'jasmin', 'juicy', 'ketonic', 'lactonic', 'lavender',
    'leafy', 'leathery', 'lemon', 'lily', 'malty', 'meaty',
    'medicinal', 'melon', 'metallic', 'milky', 'mint', 'muguet',
    'mushroom', 'musk', 'musty', 'natural', 'nutty', 'odorless',
    'oily', 'onion', 'orange', 'orangeflower', 'orris', 'ozone',
    'peach', 'pear', 'phenolic', 'pine', 'pineapple', 'plum',
    'popcorn', 'potato', 'powdery', 'pungent', 'radish', 'raspberry',
    'ripe', 'roasted', 'rose', 'rummy', 'sandalwood', 'savory',
    'sharp', 'smoky', 'soapy', 'solvent', 'sour', 'spicy',
    'strawberry', 'sulfurous', 'sweaty', 'sweet', 'tea', 'terpenic',
    'tobacco', 'tomato', 'tropical', 'vanilla', 'vegetable', 'vetiver',
    'violet', 'warm', 'waxy', 'weedy', 'winey', 'woody',
]


@tool(parse_docstring=True)
def find_molecules_from_smells(smells:list[Literal[
    'alcoholic', 'aldehydic', 'alliaceous', 'almond', 'amber', 'animal',
    'anisic', 'apple', 'apricot', 'aromatic', 'balsamic', 'banana',
    'beefy', 'bergamot', 'berry', 'bitter', 'black currant', 'brandy',
    'burnt', 'buttery', 'cabbage', 'camphoreous', 'caramellic', 'cedar',
    'celery', 'chamomile', 'cheesy', 'cherry', 'chocolate', 'cinnamon',
    'citrus', 'clean', 'clove', 'cocoa', 'coconut', 'coffee',
    'cognac', 'cooked', 'cooling', 'cortex', 'coumarinic', 'creamy',
    'cucumber', 'dairy', 'dry', 'earthy', 'ethereal', 'fatty',
    'fermented', 'fishy', 'floral', 'fresh', 'fruit skin', 'fruity',
    'garlic', 'gassy', 'geranium', 'grape', 'grapefruit', 'grassy',
    'green', 'hawthorn', 'hay', 'hazelnut', 'herbal', 'honey',
    'hyacinth', 'jasmin', 'juicy', 'ketonic', 'lactonic', 'lavender',
    'leafy', 'leathery', 'lemon', 'lily', 'malty', 'meaty',
    'medicinal', 'melon', 'metallic', 'milky', 'mint', 'muguet',
    'mushroom', 'musk', 'musty', 'natural', 'nutty', 'odorless',
    'oily', 'onion', 'orange', 'orangeflower', 'orris', 'ozone',
    'peach', 'pear', 'phenolic', 'pine', 'pineapple', 'plum',
    'popcorn', 'potato', 'powdery', 'pungent', 'radish', 'raspberry',
    'ripe', 'roasted', 'rose', 'rummy', 'sandalwood', 'savory',
    'sharp', 'smoky', 'soapy', 'solvent', 'sour', 'spicy',
    'strawberry', 'sulfurous', 'sweaty', 'sweet', 'tea', 'terpenic',
    'tobacco', 'tomato', 'tropical', 'vanilla', 'vegetable', 'vetiver',
    'violet', 'warm', 'waxy', 'weedy', 'winey', 'woody',
]] = []):

    """
    Returns top 5 molecules matching the requested odor descriptors.

    Args:

        smells: A list of comma seperated string values, that would be used for search. Each string represents a smell.
        example call : find_molecules_from_smells(["apple", "fruity"])
        NO SPACES ALLOWED BETWEEN SMELLS. THIS IS NOT ALLOWED : ['green apple']
        THIS FUNCTION DOESN'T TAKE DICTIONARIES
    Note:
        our avaialble smells are only one word smells/odors. no combinations.
        Any smells you are given should be translated to the avaiable odors here :

            ['alcoholic', 'aldehydic', 'alliaceous', 'almond', 'amber', 'animal',
            'anisic', 'apple', 'apricot', 'aromatic', 'balsamic', 'banana',
            'beefy', 'bergamot', 'berry', 'bitter', 'black currant', 'brandy',
            'burnt', 'buttery', 'cabbage', 'camphoreous', 'caramellic', 'cedar',
            'celery', 'chamomile', 'cheesy', 'cherry', 'chocolate', 'cinnamon',
            'citrus', 'clean', 'clove', 'cocoa', 'coconut', 'coffee',
            'cognac', 'cooked', 'cooling', 'cortex', 'coumarinic', 'creamy',
            'cucumber', 'dairy', 'dry', 'earthy', 'ethereal', 'fatty',
            'fermented', 'fishy', 'floral', 'fresh', 'fruit skin', 'fruity',
            'garlic', 'gassy', 'geranium', 'grape', 'grapefruit', 'grassy',
            'green', 'hawthorn', 'hay', 'hazelnut', 'herbal', 'honey',
            'hyacinth', 'jasmin', 'juicy', 'ketonic', 'lactonic', 'lavender',
            'leafy', 'leathery', 'lemon', 'lily', 'malty', 'meaty',
            'medicinal', 'melon', 'metallic', 'milky', 'mint', 'muguet',
            'mushroom', 'musk', 'musty', 'natural', 'nutty', 'odorless',
            'oily', 'onion', 'orange', 'orangeflower', 'orris', 'ozone',
            'peach', 'pear', 'phenolic', 'pine', 'pineapple', 'plum',
            'popcorn', 'potato', 'powdery', 'pungent', 'radish', 'raspberry',
            'ripe', 'roasted', 'rose', 'rummy', 'sandalwood', 'savory',
            'sharp', 'smoky', 'soapy', 'solvent', 'sour', 'spicy',
            'strawberry', 'sulfurous', 'sweaty', 'sweet', 'tea', 'terpenic',
            'tobacco', 'tomato', 'tropical', 'vanilla', 'vegetable', 'vetiver',
            'violet', 'warm', 'waxy', 'weedy', 'winey', 'woody']

        IF REQUESTED ODORS ARE NOT IN THIS LIST, FIND THE MOST CLOSE TO THEM!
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
def smiles_to_name(string: str):
    """Look up a molecule's PubChem title from its SMILES structure.
    DOESN'T NEED TO BE AN ODOR MOLCULE!

    Args:
        string: The molecule's SMILES string.

    Returns:
        the name or title of the molecule from it's SMILES structure.
    """

    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title/TXT"

    response = requests.get(url, params={"smiles":string})

    return (str(response.content)[2:-3])

@tool(parse_docstring=True)
def similar_molecules(string:str):
    """
    Look up similiar molecules to the one asked about from it's odors

    Args:
        string: The molecule's SMILES string

    """



    return

@tool(parse_docstring=True)
def find_odors_from_smiles(string:str):

    """Predict the five most likely odor descriptors for a molecule using the DNN model.

    Args:
        string: A SMILES structure
    """
    predictions = predict(model=dnn_model, smiles=string, threshold= 0.2)

    return predictions

@tool(parse_docstring=True)
def find_odors_from_molecule_name(string:str):
    """Predict the five most likely odor descriptors for a molecule using the DNN model.

    Args:
        string: A name of the molecule.
    """
    string = name_to_smiles(string)

    predictions = predict(model=dnn_model, smiles=string, threshold= 0.2)

    return predictions
