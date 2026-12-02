import pandas as pd
from sklearn.neighbors import NearestNeighbors


def load_model_KN(X):
    """Load a neirest neighbors model that searches for all neighbors
    in a given perimeter defined by radius"""

    # Nearest neighbors model
    model_KN = NearestNeighbors(radius=0.02, metric="hamming") # metric = "cosine" si on travaille avec des vecteurs poids
    model_KN.fit(X)

    return model_KN
