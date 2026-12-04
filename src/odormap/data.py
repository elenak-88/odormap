import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.model_selection import train_test_split
from odormap.preprocessing import get_odor_labels

SMILES_COL = "nonStereoSMILES"
DATA_PATH = "../DATA/train_with_name.csv"

def load_gnn_data(path=DATA_PATH, percentile=99.9):
    """Load the dataset, compute max_atoms and drop molecules larger than it.

    Returns the filtered DataFrame and max_atoms.
    """
    df = pd.read_csv(path)

    # Max number of atoms per molecule (given percentile of the dataset)
    n_atoms = np.array([Chem.MolFromSmiles(s).GetNumAtoms() for s in df[SMILES_COL]])
    max_atoms = int(np.percentile(n_atoms, percentile))

    # Remove molecules with more atoms than max_atoms
    df = df[n_atoms <= max_atoms].reset_index(drop=True)

    return df, max_atoms


def split_gnn_data(path=DATA_PATH, test_size=0.3, seed=42):
    """Split the DataFrame into train/validation sets.

    Returns X_train, X_val (SMILES) and y_train, y_val (one column per odor).
    """
    df, _ = load_gnn_data(path)
    X = df[SMILES_COL]
    y = df[get_odor_labels()]
    return train_test_split(X, y, test_size=test_size, random_state=seed)
