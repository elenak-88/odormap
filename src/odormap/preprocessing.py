import pandas as pd
import requests
from urllib.parse import quote
import numpy as np
from rdkit.Chem import PandasTools, rdFingerprintGenerator
#from langchain.tools import tool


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

#raw_data_with_name = pd.read_csv("../DATA/full_data_with_name.csv")

def get_odor_labels():
    ODOR_LABELS = [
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
    return ODOR_LABELS


def name_to_smiles(string:str):

    """function to get smiles from title, pubchem api for reference!"""

    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(string.strip(), safe='')}/property/ConnectivitySMILES/TXT"

    response = str(requests.get(url).content)[2:-3]

    return response

def smiles_to_name(string:str):

    """function to get title NOT IUPAC Name, pubchem api for reference!"""

    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title/TXT"

    response = requests.get(url, params={"smiles":string})

    return (str(response.content)[2:-3])



def replace_1_with_weights(dataframe):
    """converts ones to 1/n_descriptors in test data"""
    odors = dataframe[odor_columns]
    counts = dataframe[odor_columns].sum(axis=1)
    counts[counts == 0] = 1

    for i in odors:
        dataframe[i] = dataframe[i] / counts
    return dataframe


def add_morgan_fp(df, smiles_col="nonStereoSMILES", radius=2, fp_size=512):

    """Ajoute les colonnes ROMol et morgan au DataFrame."""

## FingerprintGenerator
    # Rayon 0 : l'atome seul (son type).
    # Rayon 1 : l'atome et ses voisins directs.
    # Rayon 2 : l'atome et les voisins de ses voisins, soit des fragments de 2 liaisons de rayon.

    # Le rayon 2 est la convention classique, appelée ECFP4 : le meilleur compromis entre des fragments assez grands pour être informatifs
    # (un cycle avec son substituant, une fonction ester) et assez petits pour se répéter d'une molécule à l'autre.
    # Avec un rayon plus grand, les fragments deviennent très spécifiques, donc rares, et le modèle apprend moins bien.
    # À 3 (ECFP6) est parfois meilleur sur de grands jeux de données.

    # La taille (fpSize=512 ou 2048) est le nombre de bits du vecteur final.
    # - 512 : un vecteur léger et rapide, mais plus de collisions, donc une information un peu brouillée.
    # - 2048 : moins de collisions, mais un tableau 4 fois plus grand, plus lent pour un modèle simple.

    # On commence par 512 et on verra à la fin si le resultat de model est meilleur avec 2048

    morgan = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=fp_size)

    df_morgan = df.copy()
    PandasTools.AddMoleculeColumnToFrame(df_morgan, smiles_col, "ROMol")
    df_morgan = df_morgan[df_morgan["ROMol"].notna()].reset_index(drop=True)   # retire les SMILES invalides
    df_morgan["morgan"] = df_morgan["ROMol"].apply(morgan.GetFingerprintAsNumPy)
    return df_morgan



#@tool("search_by_odor")
def find_molecules_from_smells(smells:list[str]) -> list[str]:

    """
    Returns top 5 molecules matching the requested odor descriptors.

    Args:

        smells: list of comma seperated values, that would be used for search.
    """

    df = raw_data_with_name

    odors = df[odor_columns] > 0
    smells = list(dict.fromkeys(smells))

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
