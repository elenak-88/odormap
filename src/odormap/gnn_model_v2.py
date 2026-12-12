"""Graph Neural Network (GCN) for odor prediction, built with Keras."""
import keras
import numpy as np
import joblib

from pathlib import Path
from rdkit import Chem
from keras import layers, regularizers
from odormap.data import load_gnn_data, split_gnn_data
from odormap.preprocessing import get_odor_labels

SMILES_COL = "nonStereoSMILES"
DATA_PATH = "../DATA/train_with_name.csv"

# FUNCTION MOVED TO DATA.PY
# def compute_max_atoms(smiles_list, percentile=99.9):
#     """Return the number of atoms at the given percentile."""

#     n_atoms = [Chem.MolFromSmiles(s).GetNumAtoms() for s in smiles_list]
#     return int(np.percentile(n_atoms, percentile))

# Max size of molecules (99,9%)

df_gnn, MAX_ATOMS = load_gnn_data(path=DATA_PATH)

# ATOMS: the selected chemical elements C N O F P S Cl Br I.
# Any other element, such as Si, B or Se, falls into the "other" category of one_hot.
ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53]  # Atomic number for C N O F P S Cl Br I


def one_hot(value, choices):
    """One-hot encoding with an extra 'other' category."""
    # one_hot(6, ATOMS)   # carbon    -> [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]  (size 9 ATOMS +1 for Others)
    # one_hot(7, ATOMS)   # nitrogen  -> [0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    # one_hot(8, ATOMS)   # oxygen    -> [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    # one_hot(14, ATOMS)  # silicon   -> [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]  <- "other"
    return [float(value == c) for c in choices] + [float(value not in choices)]

def atom_features(atom):
    """Return a 14-value feature vector for one atom: element one-hot (10) + 4 properties."""
    # Element as one-hot (C, N, O, F, P, S, Cl, Br, I + 'other')
    atom_encoded = one_hot(atom.GetAtomicNum(), ATOMS)

    # Number of heavy-atom neighbors (position in the molecule: chain end, chain, branch)
    degree = atom.GetDegree()

    # Number of hydrogens: distinguishes functional groups with the same element
    # Alcohol '-OH'       => O with 1 H, typical odor: alcoholic
    # Ether/ester '-O-'   => O with 0 H, typical odor: fruity (esters)
    n_hydrogens = atom.GetTotalNumHs()

    # Aromatic + ring: both are needed to separate three cases
    # Chain (0, 0): fatty, waxy, fruity esters
    # Non-aromatic ring (1, 0): terpenes -> minty, camphoreous, woody
    # Aromatic ring (1, 1): vanilla, almond, spicy, phenolic
    # In SMILES, aromatic atoms are written in lowercase (c, o, n)
    in_ring = float(atom.IsInRing())
    aromatic = float(atom.GetIsAromatic())

    return atom_encoded + [degree, n_hydrogens, in_ring, aromatic]

"""More complex function if we want to test later"""
# # HYBRIDS: atom hybridization
# Hybridization describes the geometry of the bonds around the atom:
# SP = linear; SP2 = planar, with double bond or aromatic ring; SP3 = tetrahedral, signle bonds only(ethanol)
# HYBRIDS = [
#     Chem.HybridizationType.SP,
#     Chem.HybridizationType.SP2,
#     Chem.HybridizationType.SP3,
# ]
#
# def atom_features(atom):
#     """Vector describing one atom."""
#     return (
#         one_hot(atom.GetAtomicNum(), ATOMS)
#         + one_hot(atom.GetDegree(), [0, 1, 2, 3, 4])
#         + one_hot(atom.GetTotalNumHs(), [0, 1, 2, 3])
#         + one_hot(atom.GetHybridization(), HYBRIDS)
#         + [float(atom.GetIsAromatic()), float(atom.IsInRing()), float(atom.GetFormalCharge())]
#     )


N_ATOM_FEAT = len(atom_features(Chem.MolFromSmiles("C").GetAtomWithIdx(0))) #size of the feature vector for one atom (10 +4)


def to_graphs(smiles_list, max_atoms=MAX_ATOMS):
    """SMILES -> [X atoms, A normalized adjacency], zero-padded to max_atoms."""
    smiles_list = list(smiles_list)
    n_mol = len(smiles_list)
    X = np.zeros((n_mol, max_atoms, N_ATOM_FEAT), dtype="float32")
    A = np.zeros((n_mol, max_atoms, max_atoms), dtype="float32")

    for k, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi}")
        n = mol.GetNumAtoms()
        if n > max_atoms:
            raise ValueError(f"Molecule too large ({n} atoms, max {max_atoms}): {smi}")

        X[k, :n] = [atom_features(a) for a in mol.GetAtoms()]
        adj = Chem.GetAdjacencyMatrix(mol) + np.eye(n)
        d = 1.0 / np.sqrt(adj.sum(axis=1))
        A[k, :n, :n] = adj * d[:, None] * d[None, :]

    return [X, A]


def odor_weights(y):
    """Per-odor weight: rare odors get a larger weight (OpenPOM-style log balancing)."""
    counts = np.maximum(np.asarray(y).sum(axis=0), 1)   # avoid division by zero
    return np.log1p(counts.max() / counts).astype("float32")


def weighted_bce(weights):
    """Binary cross-entropy where the positive term of each odor is multiplied by its weight."""
    w = keras.ops.convert_to_tensor(weights)

    def loss(y_true, y_pred):
        y_pred = keras.ops.clip(y_pred, 1e-7, 1 - 1e-7)
        bce = -(w * y_true * keras.ops.log(y_pred)
                + (1 - y_true) * keras.ops.log(1 - y_pred))
        return keras.ops.mean(bce, axis=-1)

    return loss

def gnn_fit(X_gnn_train, y_gnn_train, epochs=1000, batch_size=64,
            learning_rate=3e-4, l2=5e-5, seed=42, verbose=0, use_odor_weights=True):
    """Fit a multi-label graph neural network: one sigmoid output per odor."""
    keras.utils.set_random_seed(seed)

    X, A = to_graphs(X_gnn_train)
    y = np.asarray(y_gnn_train, dtype="float32")

    # Shuffle before validation_split (which takes the last rows)
    idx = np.random.default_rng(seed).permutation(len(y))
    X, A, y = X[idx], A[idx], y[idx]

    # --- Model ---
    x_in = keras.Input(shape=(MAX_ATOMS, N_ATOM_FEAT))
    a_in = keras.Input(shape=(MAX_ATOMS, MAX_ATOMS))

    h = layers.Dense(256, use_bias=False)(x_in)            # no bias: padded atoms stay at 0
    for _ in range(3):                                     # 3 graph convolution layers
        msg = layers.Dot(axes=(2, 1))([a_in, h])           # each atom receives its neighbors
        h_new = layers.Dense(256, activation="relu", use_bias=False,
                             kernel_regularizer=regularizers.l2(l2))(msg)
        h = layers.Add()([h, layers.Dropout(0.3)(h_new)])  # residual connection
    h = layers.Activation("relu")(h)

    g = layers.Concatenate()([layers.GlobalAveragePooling1D()(h),
                              layers.GlobalMaxPooling1D()(h)])  # one vector per molecule
    g = layers.Dense(512, activation="relu", kernel_regularizer=regularizers.l2(l2))(g)
    g = layers.Dropout(0.5)(g)
    out = layers.Dense(y.shape[1], activation="sigmoid")(g)

    model = keras.Model([x_in, a_in], out)

    # --- Training ---
    # Weighted loss: missing a rare odor costs more than missing a frequent one
    loss = weighted_bce(odor_weights(y)) if use_odor_weights else "binary_crossentropy"
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=loss,
        metrics=[keras.metrics.AUC(name="auc", multi_label=True)],
    )
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=8, restore_best_weights=True
    )
    model.fit(
        [X, A], y,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=verbose,
    )

    # Recompile with a standard loss so joblib can save/load the model
    # without the custom loss function (weights are kept, only used for training)
    model.compile(loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc", multi_label=True)])
    return model

def train_and_save_gnn_model_v2(do_train_test_split=False,
               data_path=DATA_PATH,
               model_path="../models/gnn_model.joblib",
               use_odor_weights=True):
    """Train the GNN and save it with joblib.

    do_train_test_split: True -> train on the train set only, False -> train on all data
    data_path: CSV file with the dataset
    model_path: where to save the model, including the file name
    """
    if do_train_test_split:
        X, X_val, y, y_val = split_gnn_data(data_path)
    else:
        df, _ = load_gnn_data(data_path)
        X = df[SMILES_COL]
        y = df[get_odor_labels()]

    # Fit model
    gnn_model = gnn_fit(X, y, use_odor_weights=use_odor_weights)

    # Save model (works with recent Keras versions; otherwise use model.save())
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(gnn_model, model_path, compress=3)
    print(f"Model saved: {model_path}")

    return gnn_model
