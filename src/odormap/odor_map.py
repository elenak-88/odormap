import pandas as pd
import keras
from sklearn.decomposition import PCA
import umap
import numpy as np
import matplotlib.pyplot as plt
from odormap.models import load_model_KN, dnn_fit
from odormap.preprocessing import add_morgan_fp, get_odor_labels
from odormap.gnn_model import to_graphs
from odormap.data import load_gnn_data
from matplotlib.patches import Ellipse
import matplotlib
matplotlib.use("Agg")
from scipy.spatial import ConvexHull
from scipy.stats import gaussian_kde
import plotly.graph_objects as go
from matplotlib.colors import to_rgb
import joblib

# Palette ODORMAP (estimée depuis la capture)
PALETTE = {
    "plum":      "#3A1B4F",  # titre / texte
    "purple":    "#6B35B0",  # violet du bouton
    "magenta":   "#C2308F",  # rose/magenta des volutes
    "orange":    "#F58A2E",  # orange des reflets
    "lavender":  "#C9B8E8",  # points de fond
    "bg_paper":  "#FDF9FC",  # fond de la carte
    "bg_plot":   "#FAF6FD",  # fond du graphique
    "grid":      "rgba(107, 53, 176, 0.12)",
}

ODOR_COLORS = [
    "#2E0F3D",  # prune profond
    # "#5B2A86",  # violet soutenu
    "#A26ACD",  # violet vif
    # "#C231CD",  # orchidée
    "#E63F9E",  # magenta
    # "#FF5A5F",  # rouge corail
    "#F87A2C",  # orange vif
    "#FFD685",  # jaune ambré
    "#84C69B",  # vert sauge (rupture visuelle)
    "#4D9DE0",  # bleu clair (rupture visuelle)
]

def get_df_index_similar_odors(odor, df):
    """
    # Return indexes of the dataframe with similar odors
    odor: binary vector of odors descriptors
    """

    # load data
    # df = pd.read_csv("DATA/full_data_with_name.csv")

    # Dataframe with odors binary vectors (non classification task)
    X_train = df.drop(columns=["nonStereoSMILES", "name", "descriptors"])

    # load model that will bit fitted on df
    model = load_model_KN(X_train)

    # find close odor with radius defined in load_model
    indices = model.radius_neighbors([odor], sort_results=True)

    # molecules names
    similar_molecules = df["name"].iloc[indices[1][0]]

    return X_train, indices[1][0], similar_molecules.dropna()


def get_zone(label, df, odors_list):

    X_label = df["label"]
    return points_2d


def plot_zone(points_2d, label, color=None, alpha=0.25):
    hull = ConvexHull(points_2d)
    verts = points_2d[hull.vertices]
    poly = plt.Polygon(
        verts,
        facecolor=color, edgecolor=color,
        alpha=alpha, linewidth=1.5, label=label,
    )
    plt.gca().add_patch(poly)


def _rgba(color, a):
    r, g, b = (int(255 * c) for c in to_rgb(color))
    return f"rgba({r},{g},{b},{a})"



def plot_density_zone(fig, points_2d, label, color="#C2308F",
                      mass=0.8, alpha=0.3, grid_size=200,
                      background=True):
    kde = gaussian_kde(points_2d.T)
    pad = 0.2 * (points_2d.max(axis=0) - points_2d.min(axis=0))
    xmin, ymin = points_2d.min(axis=0) - pad
    xmax, ymax = points_2d.max(axis=0) + pad
    x = np.linspace(xmin, xmax, grid_size)
    y = np.linspace(ymin, ymax, grid_size)
    xx, yy = np.meshgrid(x, y)
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    level = float(np.quantile(kde(points_2d.T), 1 - mass))

    # extraction des polygones du contour (sans rien afficher)
    fig_tmp, ax = plt.subplots()
    cs = ax.contour(xx, yy, zz, levels=[level])
    paths = cs.get_paths() if hasattr(cs, "get_paths") else cs.collections[0].get_paths()
    plt.close(fig_tmp)

    n_before = len(fig.data)

    first = True
    for path in paths:
        for poly in path.to_polygons():
            fig.add_trace(go.Scatter(
                x=poly[:, 0], y=poly[:, 1],
                mode="lines",
                fill="toself",
                fillcolor=_rgba(color, alpha),
                line=dict(color=color, width=1.5),
                name=label,
                legendgroup=label,
                showlegend=first,
                hoverinfo="skip",
                meta="zone",
            ))
            first = False

    if background:
        old, new = fig.data[:n_before], fig.data[n_before:]
        # position juste après la dernière trace "base" ou "zone" existante
        pos = 0
        for i, tr in enumerate(old):
            if tr.meta in ("base", "zone"):
                pos = i + 1
        fig.data = old[:pos] + new + old[pos:]

    return fig


def plot_odor_map(X_2d, query_2d=None, neighbors_2d=None, neighbors_names=None):

    fig = go.Figure()

    # Toutes les molécules
    fig.add_trace(go.Scatter(
        x=X_2d[:, 0],
        y=X_2d[:, 1],
        mode="markers",
        marker=dict(color=PALETTE["lavender"], opacity=0.55, size=6),
        name="All molecules",
        hoverinfo="skip",
        meta="base",
    ))

    # Les 5 voisins
    if neighbors_2d is not None:
        fig.add_trace(go.Scatter(
            x=neighbors_2d[:, 0],
            y=neighbors_2d[:, 1],
            mode="markers",
            marker=dict(
                color=PALETTE["orange"],
                size=10,
                line=dict(color=PALETTE["plum"], width=1),
            ),
            hovertext=neighbors_names.tolist(),
            hoverinfo="text",
            name="Molecules with a similar odor",
        ))

    if query_2d is not None:
        # Liens requête -> voisins
        if neighbors_2d is not None:
            for neighbor in neighbors_2d:
                fig.add_trace(go.Scatter(
                    x=[query_2d[0, 0], neighbor[0]],
                    y=[query_2d[0, 1], neighbor[1]],
                    mode="lines",
                    line=dict(color=PALETTE["purple"], dash="dash", width=1.2),
                    opacity=0.45,
                    showlegend=False,
                    hoverinfo="skip",
                ))

        # Molécule requête
        fig.add_trace(go.Scatter(
            x=query_2d[:, 0],
            y=query_2d[:, 1],
            mode="markers",
            marker=dict(
                color=PALETTE["magenta"],
                size=16,
                symbol="star",
                line=dict(color=PALETTE["plum"], width=1),
            ),
            name="Requested molecule",
        ))

    fig.update_layout(
        width=600,
        height=600,
        title=dict(
            x=0.5,
            xanchor="center",
            text="ODOR MAP",
            font=dict(color=PALETTE["plum"], size=18),
        ),
        xaxis_title="Axis 1",
        yaxis_title="Axis 2",
        template="plotly_white",
        paper_bgcolor=PALETTE["bg_paper"],
        plot_bgcolor=PALETTE["bg_plot"],
        font=dict(color=PALETTE["plum"]),
        xaxis=dict(showgrid=True, gridcolor=PALETTE["grid"],
                   zeroline=False, linecolor=PALETTE["grid"]),
        yaxis=dict(showgrid=True, gridcolor=PALETTE["grid"],
                   zeroline=False, linecolor=PALETTE["grid"]),
        legend=dict(
            x=0.5,
            y=0.98,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor=PALETTE["grid"],
            borderwidth=1,
        ),
        hoverlabel=dict(
            bgcolor=PALETTE["plum"],
            font=dict(color="white"),
            bordercolor=PALETTE["purple"],
        ),
    )

    return fig

def plot_odor_map_3d(X_3d, query_3d=None, neighbors_3d=None):

    fig = go.Figure()

    # Affichage de toutes les molécules
    fig.add_trace(go.Scatter3d(
        x=X_3d[:, 0],
        y=X_3d[:, 1],
        z=X_3d[:, 2],
        mode="markers",
        marker=dict(color="lightgray", opacity=0.4, size=3),
        name="All molecules"
    ))

    # Affichage des 5 voisins
    if neighbors_3d is not None:
        fig.add_trace(go.Scatter3d(
            x=neighbors_3d[:, 0],
            y=neighbors_3d[:, 1],
            z=neighbors_3d[:, 2],
            mode="markers",
            marker=dict(color="green", size=5),
            name="Closest odors"
        ))

    if query_3d is not None:
        # Affichage de la molécule requête
        fig.add_trace(go.Scatter3d(
            x=query_3d[:, 0],
            y=query_3d[:, 1],
            z=query_3d[:, 2],
            mode="markers",
            marker=dict(color="red", size=8, symbol="diamond"),
            name="Requested molecule"
        ))

        # Relier la requête aux voisins
        if neighbors_3d is not None:
            for neighbor in neighbors_3d:
                fig.add_trace(go.Scatter3d(
                    x=[query_3d[0, 0], neighbor[0]],
                    y=[query_3d[0, 1], neighbor[1]],
                    z=[query_3d[0, 2], neighbor[2]],
                    mode="lines",
                    line=dict(color="rgba(0,0,0,0.3)", dash="dash", width=2),
                    showlegend=False,
                    hoverinfo="skip"
                ))

    fig.update_layout(
        width=600,
        height=600,
        title="Closests neighbors in odors space",
        template="plotly_white",
        scene=dict(
            xaxis=dict(title="Axis 1", showgrid=True, gridcolor="rgba(0,0,0,0.2)"),
            yaxis=dict(title="Axis 2", showgrid=True, gridcolor="rgba(0,0,0,0.2)"),
            zaxis=dict(title="Axis 3", showgrid=True, gridcolor="rgba(0,0,0,0.2)"),
        ),
    )

    return fig



def plot_odor_neighbors_on_odor_map(odor, dimension=2, reducer_type="UMAP"):
    """plot odors map with close neighboors of the input
    odor: binary vector of odors descriptors
    """
    # find df indices of neighbors
    df = pd.read_csv("DATA/full_data_with_name.csv")
    X_train, indices, neighbors_names = get_df_index_similar_odors(odor, df)

    # 2D reduction and projection in new coordinates
    if reducer_type=="PCA":
        # reducer = PCA(n_components=dimension)
        reducer = joblib.load("models/reducer_pca.joblib")
    elif reducer_type=="UMAP":
        # reducer = umap.UMAP(n_components=dimension, metric="cosine", random_state=42)
        reducer = joblib.load("models/reducer_umap.joblib")
    else:
        print("reducer type can be 'UMAP' or 'PCA', default is UMAP")

    # Toutes les molécules dans les coordonnées du PCA
    X_nd = reducer.transform(X_train)

    # odor dans les coordonnées du PCA
    odor_nd = reducer.transform(odor.reshape(1, -1))

    # les voisins trouvés dans les coordonnées du PCA
    neighbors_nd = X_nd[indices]

    # Affichage de la map
    if dimension == 2:
        fig = plot_odor_map(X_nd, odor_nd, neighbors_nd, neighbors_names)
    elif dimension == 3:
        fig = plot_odor_map_3d(X_nd, odor_nd, neighbors_nd)
    else:
        print("dimension must be 2 or 3")

    ### get labels of all odor descriptors
    labels = get_odor_labels()

    odors_labels = [labels[i] for i,elt in enumerate(odor.astype(int)) if elt==1]


    # plot zones of odor labels
    for i, odor_label in enumerate(odors_labels):
        odor_descriptor = np.array([int(label==odor_label) for label in labels])
        _, index_odor_label, _ = get_df_index_similar_odors(odor_descriptor, df)

        odor_label_2d = X_nd[index_odor_label]
        fig = plot_density_zone(fig, odor_label_2d, label=odor_label, color=ODOR_COLORS[i % len(ODOR_COLORS)], mass=0.5, grid_size=400)

    return fig, neighbors_names


def plot_odor_neighbors_on_RNN_map(odor, dimension=2, reducer_type="UMAP"):
    """plot odors map with close neighboors of the input
    odor: binary vector of odors descriptors
    model: model from models folder
    dimension: 2 or 3
    reducer: UMAP or PCA
    """

    # Load data for dnn model
    df = pd.read_csv("DATA/train_with_name.csv")
    df_morgan = add_morgan_fp(df)

    y_train_dnn = df_morgan.copy().drop(columns=["nonStereoSMILES", "morgan", "ROMol", "name", "descriptors"])
    X_train_dnn = df_morgan.copy()["morgan"]

    # Get last layer before output
    # DNN
    embedder = keras.Sequential(model.layers[:3])
    embedder.build((None, model.input_shape[1]))

    Z = embedder.predict(np.stack(X_train_dnn.values), verbose=0) # (n, 256)

    if reducer_type=="PCA":
        reducer = PCA(n_components=dimension)
    elif reducer_type=="UMAP":
        reducer = umap.UMAP(n_components=dimension, metric="cosine", random_state=42)
    else:
        print("reducer type can be 'UMAP' or 'PCA', default is UMAP")

    # Projection du dataset
    # find df indices of neighbors
    _, indices, neighbors_names = get_df_index_similar_odors(odor)
    X_nd = reducer.fit_transform(Z)

    # Coordonnées des voisins
    neighbors_nd = X_nd[indices]

    # Affichage de la map
    if dimension == 2:
        fig = plot_odor_map(X_nd, None, neighbors_nd, neighbors_names)
    elif dimension == 3:
        fig = plot_odor_map_3d(X_nd, None, neighbors_nd)
    else:
        print("dimension must be 2 or 3")

    return fig


def plot_odor_neighbors_on_GNN_map(odor, dimension=2, reducer_type="UMAP"):
    """plot odors map with close neighboors of the input
    odor: binary vector of odors descriptors
    model: model from models folder
    dimension: 2 or 3
    reducer: UMAP or PCA
    """

    # Load data for dnn model
    df_gnn, MAX_ATOMS = load_gnn_data()

    y_train_gnn = df_gnn.copy().drop(columns=["name", "descriptors"])
    X_train_gnn = df_gnn.copy()["nonStereoSMILES"]

    # Get last layer before output

    # GNN
    model = joblib.load("models/gnn_model.joblib")
    embedder = keras.Model(
        inputs=model.inputs,
        outputs=model.layers[20].output,   # dropout_108, ou model.layers[-2].output
        )

    Z = embedder.predict(to_graphs(X_train_gnn), verbose=0) # (n, 256)

    if reducer_type=="PCA":
        reducer = PCA(n_components=dimension)
    elif reducer_type=="UMAP":
        reducer = umap.UMAP(n_components=dimension, n_neighbors=15, random_state=42)
    else:
        print("reducer type can be 'UMAP' or 'PCA', default is UMAP")

    # Projection du dataset
    X_nd = reducer.fit_transform(Z)

    # find df indices of neighbors
    _, indices, neighbors_names = get_df_index_similar_odors(odor, df_gnn)

    # Coordonnées des voisins
    neighbors_nd = X_nd[indices]

    # Affichage de la map
    if dimension == 2:
        fig = plot_odor_map(X_nd, None, neighbors_nd, neighbors_names)
    elif dimension == 3:
        fig = plot_odor_map_3d(X_nd, None, neighbors_nd)
    else:
        print("dimension must be 2 or 3")

    return fig,  neighbors_names



def plot_odor_map_descriptors(reducer, scatter=False, zones=True):

    # Load data for dnn model
    df = pd.read_csv("DATA/full_data_with_name.csv")

    # find df indices of neighbors
    X_train = df.drop(columns=["nonStereoSMILES", "name", "descriptors"])

    # reducer = joblib.load("models/reducer_PCA_umap.joblib")

    # Affichage de toutes les molécules
    X_2d = reducer.transform(X_train)

    fig = go.Figure()
    # Toutes les molécules
    fig.add_trace(go.Scatter(
        x=X_2d[:, 0],
        y=X_2d[:, 1],
        mode="markers",
        marker=dict(color=PALETTE["lavender"], opacity=0.55, size=6),
        name="All molecules",
        hoverinfo="skip",
    ))


    # get most commons odors ( gives: ['fruity', 'green', 'sweet', 'floral', 'herbal', 'woody', 'fatty',
    #   'fresh', 'waxy', 'spicy', 'sulfurous', 'oily', 'tropical', 'citrus',
    #   'nutty', 'earthy', 'rose', 'meaty', 'apple', 'vegetable'])
    descriptors = df.drop(columns=["nonStereoSMILES", "name", "descriptors"]).sum(axis=0).sort_values(ascending=False).iloc[[0,1,3,5,6,9,10]].index

    descriptors_all = df.drop(columns=["nonStereoSMILES", "name", "descriptors"]).columns


    for i, descriptor in enumerate(descriptors):  # dict {nom: array (n,2)}
        index = list(descriptors_all).index(descriptor)
        odor = np.zeros(len(descriptors_all))
        odor[index] = 1

        # get closest molecule to this single descriptor
        _, indices, neighbors_names = get_df_index_similar_odors(odor, df)

        # Projection de la molécule requête
        descriptor_2d = X_2d[indices]

        # affichage des 5 voisins
        if zones:
            fig = plot_density_zone(fig, descriptor_2d, label=descriptor, color=ODOR_COLORS[i % len(ODOR_COLORS)], mass=0.5, grid_size=400)

        if scatter:
            fig.add_trace(go.Scatter(
                        x=descriptor_2d[:, 0],
                        y=descriptor_2d[:, 1],
                        mode="markers",
                        marker=dict(
                            color=ODOR_COLORS[i % len(ODOR_COLORS)],
                            size=10,
                            line=dict(color=PALETTE["plum"], width=1),
                        ),
                        hovertext=neighbors_names.tolist(),
                        hoverinfo="text",
                        showlegend=False
                    ))


    fig.update_xaxes(range=[-20, 8])
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)

    fig.update_layout(
            width=700,
            height=700,
            # title=dict(
            #     x=0.5,
            #     xanchor="center",
            #     text="ODOR MAP",
            #     font=dict(color=PALETTE["plum"], size=18),
            # ),
            xaxis_title=None,
            yaxis_title=None,
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=PALETTE["bg_plot"],
            font=dict(color=PALETTE["plum"]),
            xaxis=dict(showgrid=False, gridcolor=PALETTE["grid"],
                       zeroline=False, linecolor=PALETTE["grid"]),
            yaxis=dict(showgrid=False, gridcolor=PALETTE["grid"],
                       zeroline=False, linecolor=PALETTE["grid"]),
            legend=dict(
                x=0.8,
                y=0.98,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor=PALETTE["grid"],
                borderwidth=1,
            ),
            hoverlabel=dict(
                bgcolor=PALETTE["plum"],
                font=dict(color="white"),
                bordercolor=PALETTE["purple"],
            ),
        )


    return fig


def plot_RNN_map_descriptors():

    # Load data for dnn model
    df = pd.read_csv("DATA/train_with_name.csv")
    df_morgan = add_morgan_fp(df)

    y_train_dnn = df_morgan.copy().drop(columns=["nonStereoSMILES", "morgan", "ROMol", "name", "descriptors"])
    X_train_dnn = df_morgan.copy()["morgan"]

    model = dnn_fit(X_train_dnn, y_train_dnn, epochs=100, batch_size=64, seed=42)

    # Get last layer before output
    embedder = keras.Sequential(model.layers[:3])
    embedder.build((None, model.input_shape[1]))

    Z = embedder.predict(np.stack(X_train_dnn.values), verbose=0) # (n, 256)

    # reducer = PCA(n_components=dimension)
    reducer = umap.UMAP(n_components=2, metric="cosine", random_state=42)

    # Affichage de toutes les molécules
    X_2d = reducer.fit_transform(Z) # y_train_dnn is equivalent to X_train for KNeighboors model (odors descriptors)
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

def plot_GNN_map_descriptors(reducer, scatter=False, zones=True):
    """plot odors map with close neighboors of the input
    odor: binary vector of odors descriptors
    model: model from models folder
    dimension: 2 or 3
    reducer: UMAP or PCA
    """

    # Load data for dnn model
    df_gnn, MAX_ATOMS = load_gnn_data()

    y_train_gnn = df_gnn.copy().drop(columns=["name", "descriptors"])
    X_train_gnn = df_gnn.copy()["nonStereoSMILES"]

    # Get last layer before output

    # GNN
    model = joblib.load("models/gnn_model.joblib")
    embedder = keras.Model(
        inputs=model.inputs,
        outputs=model.layers[20].output,   # dropout_108, ou model.layers[-2].output
        )

    Z = embedder.predict(to_graphs(X_train_gnn), verbose=0) # (n, 256)

    # Projection du dataset
    X_2d = reducer.fit_transform(Z)

    fig = go.Figure()
    # Toutes les molécules
    fig.add_trace(go.Scatter(
        x=X_2d[:, 0],
        y=X_2d[:, 1],
        mode="markers",
        marker=dict(color=PALETTE["lavender"], opacity=0.55, size=6),
        name="All molecules",
        hoverinfo="skip",
    ))


    # get most commons odors ( gives: ['fruity', 'green', 'sweet', 'floral', 'herbal', 'woody', 'fatty',
    #   'fresh', 'waxy', 'spicy', 'sulfurous', 'oily', 'tropical', 'citrus',
    #   'nutty', 'earthy', 'rose', 'meaty', 'apple', 'vegetable'])
    descriptors = df_gnn.drop(columns=["nonStereoSMILES", "name", "descriptors"]).sum(axis=0).sort_values(ascending=False).iloc[[0,1,3,5,6,9,10]].index

    descriptors_all = df_gnn.drop(columns=["nonStereoSMILES", "name", "descriptors"]).columns


    for i, descriptor in enumerate(descriptors):  # dict {nom: array (n,2)}
        index = list(descriptors_all).index(descriptor)
        odor = np.zeros(len(descriptors_all))
        odor[index] = 1

        # get closest molecule to this single descriptor
        _, indices, neighbors_names = get_df_index_similar_odors(odor, df_gnn)

        # Projection de la molécule requête
        descriptor_2d = X_2d[indices]

        # affichage des 5 voisins
        if zones:
            fig = plot_density_zone(fig, descriptor_2d, label=descriptor, color=ODOR_COLORS[i % len(ODOR_COLORS)], mass=0.5, grid_size=400)

        if scatter:
            fig.add_trace(go.Scatter(
                        x=descriptor_2d[:, 0],
                        y=descriptor_2d[:, 1],
                        mode="markers",
                        marker=dict(
                            color=ODOR_COLORS[i % len(ODOR_COLORS)],
                            size=10,
                            line=dict(color=PALETTE["plum"], width=1),
                        ),
                        hovertext=neighbors_names.tolist(),
                        hoverinfo="text",
                        showlegend=False
                    ))


    # fig.update_xaxes(range=[-20, 8])
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)

    fig.update_layout(
            width=700,
            height=700,
            # title=dict(
            #     x=0.5,
            #     xanchor="center",
            #     text="ODOR MAP",
            #     font=dict(color=PALETTE["plum"], size=18),
            # ),
            xaxis_title=None,
            yaxis_title=None,
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor=PALETTE["bg_plot"],
            font=dict(color=PALETTE["plum"]),
            xaxis=dict(showgrid=False, gridcolor=PALETTE["grid"],
                        zeroline=False, linecolor=PALETTE["grid"]),
            yaxis=dict(showgrid=False, gridcolor=PALETTE["grid"],
                        zeroline=False, linecolor=PALETTE["grid"]),
            legend=dict(
                x=0.8,
                y=0.98,
                xanchor="left",
                yanchor="top",
                bgcolor="rgba(255,255,255,0.75)",
                bordercolor=PALETTE["grid"],
                borderwidth=1,
            ),
            hoverlabel=dict(
                bgcolor=PALETTE["plum"],
                font=dict(color="white"),
                bordercolor=PALETTE["purple"],
            ),
        )

    return fig


def save_PCA(n_dimensions=2):

    # load data
    df = pd.read_csv("DATA/full_data_with_name.csv")
    # Dataframe with odors binary vectors (non classification task)
    X_train = df.drop(columns=["nonStereoSMILES", "name", "descriptors"])

    # nD reduction and projection in new coordinates
    reducer = PCA(n_components=n_dimensions)

    # Toutes les molécules dans les coordonnées du PCA
    X_nd = reducer.fit_transform(X_train)

    # 2. Sauvegarde dans un fichier
    joblib.dump(reducer, "models/reducer_pca.joblib")


def save_reducer_odor(n_dimensions=2):

    # load data
    df = pd.read_csv("DATA/full_data_with_name.csv")
    # Dataframe with odors binary vectors (non classification task)
    X_train = df.drop(columns=["nonStereoSMILES", "name", "descriptors"])

    # nD reduction and projection in new coordinates
    reducer = umap.UMAP(n_components=n_dimensions, metric="cosine", random_state=42)
    # reducer = PCA(n_components=n_dimensions)

    # Toutes les molécules dans les coordonnées du PCA
    X_nd = reducer.fit_transform(X_train)

    # 2. Sauvegarde dans un fichier
    joblib.dump(reducer, "models/reducer_odor_umap.joblib")


def save_reducer_GNN(n_dimensions=2):

    # Load data for dnn model
    df_gnn, MAX_ATOMS = load_gnn_data()

    y_train_gnn = df_gnn.copy().drop(columns=["name", "descriptors"])
    X_train_gnn = df_gnn.copy()["nonStereoSMILES"]

    # Get last layer before output

    # GNN
    model = joblib.load("models/gnn_model.joblib")
    embedder = keras.Model(
        inputs=model.inputs,
        outputs=model.layers[20].output,   # dropout_108, ou model.layers[-2].output
        )

    Z = embedder.predict(to_graphs(X_train_gnn), verbose=0) # (n, 256)

    # nD reduction and projection in new coordinates
    # reducer = umap.UMAP(n_components=n_dimensions, metric="cosine", random_state=42)
    reducer = PCA(n_components=n_dimensions)

    # Toutes les molécules dans les coordonnées du PCA
    X_nd = reducer.fit_transform(Z)

    # 2. Sauvegarde dans un fichier
    joblib.dump(reducer, "reducer_GNN_pca.joblib")
