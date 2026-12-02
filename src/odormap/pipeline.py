import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def train_rf(X_train, y_train, n_estimators=300, random_state=42):
    """Entraîne un random forest multi-label"""
    # rf = RandomForestClassifier(
    #     n_estimators=n_estimators, n_jobs=-1, random_state=random_state
    # )
    rf = RandomForestClassifier(n_estimators=n_estimators,
                                class_weight="balanced_subsample",
                                min_samples_leaf=2,
                                n_jobs=-1,
                                random_state=42)
    rf.fit(X_train, y_train)
    return rf


def predict_proba_df(model, X, y_ref):
    """Probabilités « odeur présente » dans un DataFrame aligné sur y_ref (index et colonnes)."""
    columns = []
    for p in model.predict_proba(X):
        if p.shape[1] == 2:               # le modèle a vu les 2 classes
            columns.append(p[:, 1])
        else:                             # une seule classe vue : proba = 0
            columns.append(np.zeros(len(X)))
    return pd.DataFrame(np.stack(columns, axis=1), index=y_ref.index, columns=y_ref.columns)


def odors_main(proba_df, y_ref, df, i, threshold=0.5):
    """Pour la molécule i de la validation : SMILES, odeurs d'origine,
    et tableau des odeurs dont la proba dépasse le seuil."""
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
