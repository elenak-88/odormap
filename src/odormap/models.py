import joblib
import keras
import numpy as np
import pandas as pd
from pathlib import Path
from keras import layers
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from keras import regularizers
from odormap.preprocessing import add_morgan_fp


"""Odor prediction models: training, probabilities, saving."""
def to_matrix(X):
    """Return X as a 2D numpy array, even if it is a pandas Series of arrays."""
    if hasattr(X, "values"):          # Series ou DataFrame
        X = X.values
    if X.dtype == object:             # chaque case contient un tableau
        X = np.stack(X)
    return np.asarray(X)

def rfc_fit(
    X_train,
    y_train,
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,):
    """Fit a multi-label random forest."""

 #   X_train = np.stack(X_train.values)
    X_train = to_matrix(X_train)

    rfc = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=random_state,
    )
    rfc.fit(X_train, y_train)
    return rfc


# def dnn_fit(X_train, y_train, epochs=100, batch_size=64, seed=42):
#     """Fit a multi-label dense neural network: one sigmoid output per odor."""
#     keras.utils.set_random_seed(seed)

#     X = np.stack(X_train.values)
#     y = np.asarray(y_train, dtype="float32")
#     X = to_matrix(X_train).astype("float32")

#     model = keras.Sequential([
#         layers.Input(shape=(X.shape[1],)),
#         layers.Dense(512, activation="relu"),
#         layers.Dropout(0.3),
#         layers.Dense(256, activation="relu"),
#         layers.Dropout(0.3),
#         layers.Dense(y.shape[1], activation="sigmoid"),
#     ])
#     model.compile(
#         optimizer="adam",
#         loss="binary_crossentropy",
#         metrics=[keras.metrics.AUC(name="auc", multi_label=True)],
#     )
#     early_stop = keras.callbacks.EarlyStopping(
#         monitor="val_auc", mode="max", patience=8, restore_best_weights=True
#     )
#     model.fit(
#         X, y,
#         validation_split=0.15,
#         epochs=epochs,
#         batch_size=batch_size,
#         callbacks=[early_stop],
#         verbose=0,
#     )
#     return model


def dnn_fit(X_train, y_train, epochs=1000, batch_size=64, learning_rate=3e-4, l2=5e-5, seed=42):
    """Fit a multi-label dense neural network: one sigmoid output per odor."""
    # keras.utils.set_random_seed(seed)
    BEST_DNN = dict(widths=(1024, 512), dropout=0.5, learning_rate=3e-4, l2=5e-5)

    X = to_matrix(X_train).astype("float32")
    y = np.asarray(y_train, dtype="float32")

    model = keras.Sequential([
        layers.Input(shape=(X.shape[1],)),
        layers.Dense(1024, activation="relu", kernel_regularizer=regularizers.l2(l2)),
        layers.Dropout(0.5),
        layers.Dense(512, activation="relu", kernel_regularizer=regularizers.l2(l2)),
        layers.Dropout(0.5),
        # layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(l2)),
        # layers.Dropout(0.5),
        layers.Dense(y.shape[1], activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc", multi_label=True)],
    )
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_auc", mode="max", patience=8, restore_best_weights=True
    )
    model.fit(
        X, y,
        validation_split=0.15,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=0,
    )
    return model

# def predict_proba_df(model, X, y_ref):
#     """Probability that each odor is present, as a DataFrame aligned on y_ref.

#     Works with a scikit-learn model (random forest) and a Keras model (DNN).
#     """
#     X = to_matrix(X)

#     if hasattr(model, "predict_proba"):            # scikit-learn : liste de 138 tableaux
#         columns = [
#             p[:, 1] if p.shape[1] == 2 else np.zeros(len(X))   # une seule classe vue : proba = 0
#             for p in model.predict_proba(X)
#         ]
#         proba = np.stack(columns, axis=1)
#     else:                                          # Keras : matrice (n, 138)
#         proba = model.predict(np.asarray(X, dtype="float32"), verbose=0)

#     return pd.DataFrame(proba, index=y_ref.index, columns=y_ref.columns)


from odormap.gnn_model import to_graphs

# !!!! FOR PREDICTION OF -- ONE MOLECULE -- REFER TO "ODORS/PREDICT.PY" !!!
# This function is used ONLY for model validation and used in predict.py
def predict_proba_df(model, X, y_ref):
    """Probability of each odor, as a DataFrame aligned on y_ref (GNN, RF or DNN)."""
    if hasattr(model, "inputs") and len(model.inputs) == 2:     # GNN Keras: X = SMILES
        proba = model.predict(to_graphs(X), verbose=0)
    elif hasattr(model, "classes_"):                            # scikit-learn
        probas = model.predict_proba(to_matrix(X))
        proba = np.column_stack([
            p[:, list(c).index(1)] if 1 in c else np.zeros(len(p))
            for p, c in zip(probas, model.classes_)
        ])
    else:                                                       # DNN Keras: X = fingerprints
        proba = model.predict(to_matrix(X).astype("float32"), verbose=0)

    return pd.DataFrame(proba, index=y_ref.index, columns=y_ref.columns)


def combine_proba(proba_rfc, proba_dnn, w_rf=0.5):
    """Weighted average of the random forest and DNN probabilities."""
    assert proba_rfc.shape == proba_dnn.shape, "different shapes"
    assert (proba_rfc.columns == proba_dnn.columns).all(), "different columns"
    return w_rf * proba_rfc + (1 - w_rf) * proba_dnn


def predict_proba_mix(rf, dnn, X, y_ref, w_rf=0.5):
    """Combined probabilities of the random forest and the DNN."""
    return combine_proba(
        predict_proba_df(rf, X, y_ref),      # la fonction unifiée gère RF et Keras
        predict_proba_df(dnn, X, y_ref),
        w_rf,
    )

def odors_main(proba_df, y_ref, df, i, threshold=0.5):
    """For molecule i : SMILES, original descripters and a table of odors with proba > threshold."""
    idx = y_ref.index[i]
    table = pd.DataFrame({
        "proba": proba_df.iloc[i].round(2),
        "real": y_ref.iloc[i],
    })
    table = table[table["proba"] > threshold].sort_values("proba", ascending=False)
    return {
        "smiles": df.loc[idx, "nonStereoSMILES"],
        "descriptors": df.loc[idx, "descriptors"],
        "odors": table,
    }


def load_model_KN(X):
    """Load a neirest neighbors model that searches for all neighbors
    in a given perimeter defined by radius
    X: dataframe with odors binary descriptors
    """

    # Nearest neighbors model
    model_KN = NearestNeighbors(radius=0.015, metric="hamming") # metric = "cosine" si on travaille avec des vecteurs poids
    model_KN.fit(X)

    return model_KN

def save_model(type_model="dnn", do_train_test_split=False, model_path="../models/dnn_model.joblib"):
    """
    type_model: choose model for wich method .fit is already defined in models.py
    do_train_test_split: train model on all train_with_name.csv or only on 70% of the data
    model_path: where to save the model and with what name
    """

    # load data
    df = pd.read_csv("../DATA/train_with_name.csv")
    df_morgan = add_morgan_fp(df)

    y = df_morgan.copy().drop(columns=["nonStereoSMILES", "morgan", "ROMol", "name", "descriptors"])
    X = df_morgan.copy()["morgan"]

    if do_train_test_split:
        X_train, _, y_train, _ = train_test_split(X,y, test_size=0.3, random_state=42)
    else:
        X_train = X
        y_train = y

    # fit model
    if type_model == "dnn":
        model = dnn_fit(X_train, y_train)
    else:
        print("no other model yet")

    # save model
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3) #Work with recent version of keras, if not use model.save()


# def predict_proba_df(model, X, y_ref):
#     """Probability that each odor is present, in the DataFrame aligned with y_ref index and columns."""
#     columns = []
#     for p in model.predict_proba(X):
#         if p.shape[1] == 2:               # le modèle a vu les 2 classes
#             columns.append(p[:, 1])
#         else:                             # une seule classe vue : proba = 0
#             columns.append(np.zeros(len(X)))
#     return pd.DataFrame(np.stack(columns, axis=1), index=y_ref.index, columns=y_ref.columns)


# def dnn_predict_proba_df(model, X, y_ref):
#     """Probability that each odor is present, as a DataFrame aligned on y_ref."""
#     proba = model.predict(np.asarray(X, dtype="float32"), verbose=0)
#     return pd.DataFrame(proba, index=y_ref.index, columns=y_ref.columns)
