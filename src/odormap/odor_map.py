import pandas as pd
import keras
from sklearn.decomposition import PCA
import umap
import numpy as np
import matplotlib.pyplot as plt
from src.odormap.models import load_model_KN, dnn_fit
from src.odormap.preprocessing import add_morgan_fp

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
    plt.figure(figsize=(6, 6))
    plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        color="lightgray",
        alpha=0.4,
        s=20,
        label="All molecules"
    )

    # affichage des 5 voisins
    plt.scatter(
        neighbors_2d[:, 0],
        neighbors_2d[:, 1],
        color="green",
        s=50,
        label="Closest odors"
    )

    # Affichage de la molécule requête
    plt.scatter(
        query_2d[:, 0],
        query_2d[:, 1],
        color="red",
        s=50,
        marker="*",
        label="Requested molecule"
    )

    # Relier la requête aux voisins
    for neighbor in neighbors_2d:
        plt.plot(
            [query_2d[0, 0], neighbor[0]],
            [query_2d[0, 1], neighbor[1]],
            "k--",
            alpha=0.3
        )

    plt.xlabel("Axis 1")
    plt.ylabel("Axis 2")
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


def plot_odor_neighboors_on_UMAP_from_RNN_map(odor):
    """plot odors map with close neighboors of the input
    odor: binary vector of odors descriptors
    """

    # Load data for dnn model
    df = pd.read_csv("../DATA/train_with_name.csv")
    df_morgan = add_morgan_fp(df)

    y_train_dnn = df_morgan.copy().drop(columns=["nonStereoSMILES", "morgan", "ROMol", "name", "descriptors"])
    X_train_dnn = df_morgan.copy()["morgan"]

    model = dnn_fit(X_train_dnn, y_train_dnn, epochs=100, batch_size=64, seed=42)

    # Get last layer before output
    embedder = keras.Sequential(model.layers[:3])
    embedder.build((None, model.input_shape[1]))

    Z = embedder.predict(np.stack(X_train_dnn.values), verbose=0) # (n, 256)

    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)

    # Projection du dataset
    # find df indices of neighbors
    X_train, indices = get_df_index_similar_odors(odor)
    X_2d = reducer.fit_transform(X_train)

    # Projection de la molécule requête
    odor_2d = reducer.transform(odor.reshape(1, -1))

    # Coordonnées des voisins
    neighbors_2d = X_2d[indices]

    # Affichage de la map
    plot_odor_map(X_2d, odor_2d, neighbors_2d)


def plot_odor_map_descriptors():

    # Load data for dnn model
    df = pd.read_csv("../DATA/train_with_name.csv")
    df_morgan = add_morgan_fp(df)

    y_train_dnn = df_morgan.copy().drop(columns=["nonStereoSMILES", "morgan", "ROMol", "name", "descriptors"])
    X_train_dnn = df_morgan.copy()["morgan"]

    model = dnn_fit(X_train_dnn, y_train_dnn, epochs=100, batch_size=64, seed=42)

    # Get last layer before output
    embedder = keras.Sequential(model.layers[:3])
    embedder.build((None, model.input_shape[1]))

    Z = embedder.predict(np.stack(X_train_dnn.values), verbose=0) # (n, 256)

    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)

    # Affichage de toutes les molécules
    X_2d = reducer.fit_transform(y_train_dnn) # y_train_dnn is equivalent to X_train for KNeighboors model (odors descriptors)
    plt.figure(figsize=(6, 6))
    plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        color="lightgray",
        alpha=0.4,
        s=20,
        label="All molecules"
    )


    # get most commons odors ( gives: ['fruity', 'green', 'sweet', 'floral', 'herbal', 'woody', 'fatty',
    #   'fresh', 'waxy', 'spicy', 'sulfurous', 'oily', 'tropical', 'citrus',
    #   'nutty', 'earthy', 'rose', 'meaty', 'apple', 'vegetable'])
    descriptors = df.drop(columns=["nonStereoSMILES", "name", "descriptors"]).sum(axis=0).sort_values(ascending=False).head(10).index

    descriptors_all = df.drop(columns=["nonStereoSMILES", "name", "descriptors"]).columns

    for descriptor in descriptors:
        index = list(descriptors_all).index(descriptor)
        odor = np.zeros(len(descriptors_all))
        odor[index] = 1

        # get closest molecule to this single descriptor
        _, indices = get_df_index_similar_odors(odor)

        # Projection de la molécule requête
        descriptor_2d = X_2d[indices]

        # affichage des 5 voisins
        plt.scatter(
            descriptor_2d[:, 0],
            descriptor_2d[:, 1],
            s=10,
            label=descriptor
        )

    plt.xlabel("Axis 1")
    plt.ylabel("Axis 2")
    plt.title("Voisins les plus proches dans l'espace des odeurs")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.show()
