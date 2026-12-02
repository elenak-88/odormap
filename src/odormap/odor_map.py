import pandas as pd
from sklearn.decomposition import PCA
import umap
import matplotlib.pyplot as plt
from src.odormap.model_KN import load_model_KN

def get_df_index_similar_odors(odor):
    """
    # Return indexes of the dataframe with similar odors
    odor: binary vector of odors descriptors
    """

    # load data
    df = pd.read_csv("../DATA/train_with_name.csv")
    # Dataframe with odors binary vectors (non classification task)
    X_train = df.drop(columns=["nonStereoSMILES", "name", "descriptors"])

    # load model that will bit fitted on df
    model = load_model_KN(X_train)

    # find close odor with radius defined in load_model
    indices = model.radius_neighbors([odor])

    return X_train, indices[1][0]

def plot_odor_map(X_2d, query_2d, neighbors_2d):

    # Affichage de toutes les molécules
    plt.figure(figsize=(10, 8))
    plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        color="lightgray",
        alpha=0.4,
        s=20,
        label="Dataset"
    )

    # affichage des 5 voisins
    plt.scatter(
        neighbors_2d[:, 0],
        neighbors_2d[:, 1],
        color="green",
        s=50,
        label="Top 5 voisins"
    )

    # Affichage de la molécule requête
    plt.scatter(
        query_2d[:, 0],
        query_2d[:, 1],
        color="red",
        s=50,
        marker="*",
        label="Molécule requête"
    )

    # Relier la requête aux voisins
    for neighbor in neighbors_2d:
        plt.plot(
            [query_2d[0, 0], neighbor[0]],
            [query_2d[0, 1], neighbor[1]],
            "k--",
            alpha=0.3
        )

    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("Voisins les plus proches dans l'espace des odeurs")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.show()



def plot_odor_neighboors_on_PCA_map(odor):
    """plot odors map with close neighboors of the input
    odor: binary vector of odors descriptors
    """
    # find df indices of neighbors
    X_train, indices = get_df_index_similar_odors(odor)

    # PCA analysis
    pca = PCA(n_components=2)

    # Toutes les molécules dans les coordonnées du PCA
    X_2d = pca.fit_transform(X_train)

    # odor dans les coordonnées du PCA
    odor_2d = pca.transform(odor.reshape(1, -1))

    # les voisins trouvés dans les coordonnées du PCA
    neighbors_2d = X_2d[indices]

    # Affichage de la map
    plot_odor_map(X_2d, odor_2d, neighbors_2d)


def plot_odor_neighboors_on_UMAP_map(odor):
    """plot odors map with close neighboors of the input
    odor: binary vector of odors descriptors
    """
    # find df indices of neighbors
    X_train, indices = get_df_index_similar_odors(odor)

    # Réduction en 2D
    reducer = umap.UMAP(
        n_neighbors=10,
        min_dist=0.05,
        metric="hamming",
        random_state=42
    )

    # Projection du dataset
    X_2d = reducer.fit_transform(X_train)

    # Projection de la molécule requête
    odor_2d = reducer.transform(odor.reshape(1, -1))

    # Coordonnées des voisins
    neighbors_2d = X_2d[indices]

    # Affichage de la map
    plot_odor_map(X_2d, odor_2d, neighbors_2d)
