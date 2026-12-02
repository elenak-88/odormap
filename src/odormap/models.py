import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

"""Odor prediction models: training, probabilities, saving."""

def rfc_fit(
    X_train,
    y_train,
    n_estimators=300,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,):
    """Fit a multi-label random forest."""

    rfc = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        n_jobs=-1,
        random_state=random_state,
    )
    rfc.fit(X_train, y_train)
    return rfc


def predict_proba_df(model, X, y_ref):
    """Probability that each odor is present, in the DataFrame aligned with y_ref index and columns."""
    columns = []
    for p in model.predict_proba(X):
        if p.shape[1] == 2:               # le modèle a vu les 2 classes
            columns.append(p[:, 1])
        else:                             # une seule classe vue : proba = 0
            columns.append(np.zeros(len(X)))
    return pd.DataFrame(np.stack(columns, axis=1), index=y_ref.index, columns=y_ref.columns)


def odors_main(proba_df, y_ref, df, i, threshold=0.5):
    """For molecule i : SMILES, original descripters and a table of odors with proba > threshold."""
    idx = y_ref.index[i]
    table = pd.DataFrame({
        "proba": proba_df.iloc[i].round(2),
        "réel": y_ref.iloc[i],
    })
    table = table[table["proba"] > threshold].sort_values("proba", ascending=False)
    return {
        "smiles": df.loc[idx, "nonStereoSMILES"],
        "descriptors": df.loc[idx, "descriptors"],
        "odeurs": table,
    }

def save_model(model, labels, model_path="models/rf.joblib"):
    """Save the model and the list of odor descripters in a single file."""
    model_data = {"model": model, "labels": list(labels)}
    joblib.dump(model_data, model_path, compress=3)
