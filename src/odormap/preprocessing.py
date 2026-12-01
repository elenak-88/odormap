import pandas as pd
import requests
from urllib.parse import quote
import numpy as np
from rdkit.Chem import PandasTools, rdFingerprintGenerator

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

    """function to convert ones to 1/n_descriptors in data"""

    odors = dataframe.columns[3:]
    counts = dataframe[odors].sum(axis=1)
    counts[counts == 0] = 1
    for i in odors:
        dataframe[i] = dataframe[i] / counts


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
