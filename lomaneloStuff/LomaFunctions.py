import pandas as pd
import requests
from urllib.parse import quote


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
