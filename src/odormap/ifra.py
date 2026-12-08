"""IFRA 51 prohibited molecules: add SMILES to the list (via PubChem) and look molecules up.

Put this file in src/odormap/ifra.py, and ifra51_prohibited.csv in DATA/.

From a notebook:
    from odormap.ifra import build_ifra_smiles
    build_ifra_smiles()          # creates models/ifra51_prohibited_smiles.csv

From the terminal (project root):
    uv run python -m odormap.ifra
"""

import os
import time

import pandas as pd
import requests
from rdkit import Chem

# Paths built from this file's location (src/odormap/ifra.py -> project root)
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IFRA_IN = os.path.join(ROOT, "DATA", "ifra51_prohibited.csv")
IFRA_OUT = os.path.join(ROOT, "models", "ifra51_prohibited_smiles.csv")

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{cas}/property/{prop}/JSON"


def cas_to_smiles(cas):
    """Return the canonical non-stereo SMILES for a CAS number, or None if not found."""
    # PubChem renamed its SMILES properties in 2025: try the new name first, then the old ones
    for prop in ("SMILES", "IsomericSMILES", "CanonicalSMILES"):
        try:
            response = requests.get(PUBCHEM.format(cas=cas, prop=prop), timeout=15)
        except requests.RequestException:
            return None
        if response.status_code == 404:
            return None                      # CAS unknown on PubChem
        if response.status_code != 200:
            continue                         # property name not supported: try the next one
        props = response.json()["PropertyTable"]["Properties"][0]
        smiles = next((v for k, v in props.items() if "SMILES" in k), None)
        if smiles:
            mol = Chem.MolFromSmiles(smiles)
            return Chem.MolToSmiles(mol, isomericSmiles=False) if mol else None
    return None


def build_ifra_smiles(in_path=IFRA_IN, out_path=IFRA_OUT, verbose=True):
    """Add a `smiles` column to the IFRA 51 prohibited list and save it.

    `smiles` is canonical and without stereochemistry, so it matches the canonical
    nonStereoSMILES used elsewhere in the project. It stays empty for essential oils,
    resins and mixtures (kind = "natural/mixture"), which have no single structure.
    Returns the DataFrame.
    """
    df = pd.read_csv(in_path)
    smiles = []
    for i, row in df.iterrows():
        s = cas_to_smiles(row["cas"]) if row["kind"] == "molecule" else None
        smiles.append(s)
        if verbose:
            print(f"{i + 1}/{len(df)}  {row['cas']:<14} {row['ifra_name'][:40]:<40} -> {s}")
        time.sleep(0.25)                     # stay under PubChem's limit of 5 requests per second
    df["smiles"] = smiles

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}: {df['smiles'].notna().sum()} / {len(df)} rows with a SMILES "
          f"({(df['kind'] == 'molecule').sum()} rows are single molecules).")
    return df


def load_ifra_prohibited(path=IFRA_OUT):
    """Return {canonical non-stereo SMILES: IFRA name} for the prohibited molecules ({} if no file)."""
    if not os.path.exists(path):
        print(f"Warning: {path} not found, run build_ifra_smiles() first.")
        return {}
    df = pd.read_csv(path).dropna(subset=["smiles"])
    return dict(zip(df["smiles"], df["ifra_name"]))


def ifra_status(smiles, prohibited):
    """Return the IFRA name if the molecule is prohibited by IFRA 51, else None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return prohibited.get(Chem.MolToSmiles(mol, isomericSmiles=False))


if __name__ == "__main__":
    build_ifra_smiles()
