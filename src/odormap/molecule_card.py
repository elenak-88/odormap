"""Molecule card: name, structure, known/predicted status and odor probabilities."""

import base64
import contextlib
import os

import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from odormap.data import load_gnn_data, DATA_PATH
from odormap.ifra import ifra_status, load_ifra_prohibited
from odormap.models import predict_proba_df, load_model_KN
from odormap.predict import is_gnn
from odormap.preprocessing import add_morgan_fp, get_odor_labels
from odormap.odor_map import get_df_index_similar_odors

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
#DATA_PATH = os.path.join(ROOT, "DATA", "full_data_with_name.csv")
SMILES_COL = "nonStereoSMILES"
LABELS = get_odor_labels()

# OdorMap palette (estimated from the app screenshot)
PALETTE = {
    "plum": "#3A1B4F",      # title / text
    "purple": "#6B35B0",    # button purple
    "magenta": "#C2308F",   # magenta of the swirls
    "orange": "#F58A2E",    # orange highlights
    "lavender": "#C9B8E8",  # background dots
    "bg_paper": "#FDF9FC",  # card background
    "bg_plot": "#FAF6FD",   # plot background
}
TEXT_MUTED = "#7A6A88"      # muted plum for secondary text
TRACK = "#EFE7F7"           # empty part of the bars
CHECK = "#2E9E6B"           # green check mark + score for confirmed odors (only non-palette color)

# Bar colors: confirmed odor, predicted but not confirmed, new molecule (no ground truth)
GREEN, GRAY, AMBER = PALETTE["purple"], PALETTE["lavender"], PALETTE["orange"]

KNOWN_PATH = os.path.join(ROOT, "models", "known_molecules.csv.gz")

# Known molecules (canonical SMILES -> name and real odors), loaded once
if os.path.exists(KNOWN_PATH):
    _known = pd.read_csv(KNOWN_PATH).fillna("")
    KNOWN = {
        row.smiles: {"name": row.name, "odors": row.odors.split(";") if row.odors else []}
        for row in _known.itertuples()
    }
else:
    print(f"Warning: {KNOWN_PATH} not found, all molecules will be shown as predicted.")
    KNOWN = {}

# IFRA 51 prohibited molecules (canonical non-stereo SMILES -> IFRA name), loaded once
IFRA_PROHIBITED = load_ifra_prohibited()

# Names of the known molecules prohibited by IFRA 51 (never proposed as alternatives)
PROHIBITED_NAMES = {info["name"] for s, info in KNOWN.items() if s in IFRA_PROHIBITED and info["name"]}
NAME_TO_SMILES = {info["name"]: s for s, info in KNOWN.items() if info["name"]}


def odor_alternatives(target_odors, exclude_name=None, top_k=3, n_fallback=30):
    """Return the top_k molecules with the closest odors, using get_df_index_similar_odors (odor_map.py).

    The molecules come from load_gnn_data (same filtered DataFrame for the search and the names).
    get_df_index_similar_odors returns the molecules within the radius of the KNN model.
    When the radius gives fewer than top_k usable molecules (molecules with many odors
    often have no neighbor inside the radius), the n_fallback nearest neighbors of the same
    KNN model (load_model_KN) are added. Candidates are ranked by Jaccard similarity;
    molecules prohibited by IFRA 51, molecules without a name and the molecule itself are excluded.
    """
    target = set(target_odors)
    if not target:
        return []

    # odor_map.py uses paths relative to the project root ("DATA/...", "models/...")
    with contextlib.chdir(ROOT):
        # Same DataFrame for the neighbor search and the names (rows must match)
        df, _ = load_gnn_data(path=DATA_PATH, percentile=99.9)
        names = df["name"].reset_index(drop=True)

        odor = np.array([1.0 if o in target else 0.0 for o in LABELS])
        X_train, indices, _ = get_df_index_similar_odors(odor, df)
        if list(X_train.columns) != LABELS:                 # make sure the vector follows the column order
            odor = np.array([1.0 if o in target else 0.0 for o in X_train.columns])
            X_train, indices, _ = get_df_index_similar_odors(odor, df)

        candidate_idx = list(indices)
        if len(candidate_idx) < top_k + 1:                  # radius too small: add the nearest neighbors
            knn = load_model_KN(X_train)
            query = pd.DataFrame([odor], columns=X_train.columns)   # keeps feature names (no sklearn warning)
            _, nearest = knn.kneighbors(query, n_neighbors=min(n_fallback, len(X_train)))
            candidate_idx += [i for i in nearest[0] if i not in candidate_idx]

    excluded = PROHIBITED_NAMES | {exclude_name}
    query_bits = odor > 0
    candidates = []
    for i in candidate_idx:
        name = names.iloc[i]
        if pd.isna(name) or name in excluded:
            continue
        row_bits = X_train.iloc[i].to_numpy() > 0
        union = (row_bits | query_bits).sum()
        if union == 0:
            continue
        candidates.append({
            "name": name,
            "smiles": NAME_TO_SMILES.get(name, ""),
            "shared_odors": [o for o, r, q in zip(X_train.columns, row_bits, query_bits) if r and q],
            "similarity": round(float((row_bits & query_bits).sum() / union), 2),
        })

    candidates.sort(key=lambda a: (-a["similarity"], -len(a["shared_odors"])))
    return candidates[:top_k]

def canonical(smiles):
    """Canonical SMILES, so that two spellings of the same molecule match."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


# Known molecules, indexed by canonical SMILES (loaded once)
#_data = pd.read_csv(DATA_PATH)
#KNOWN = {}
# for i, s in enumerate(_data[SMILES_COL]):
#     can = canonical(s)
#     if can is not None:
#         KNOWN[can] = i

def draw_structure_png(mol, size=(300, 300)):
    """Draw the molecule as a PNG (same style as Draw.MolToImage) with a transparent background."""
    drawer = rdMolDraw2D.MolDraw2DCairo(*size)
    drawer.drawOptions().setBackgroundColour((1, 1, 1, 0))   # RGBA: alpha = 0 -> transparent
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()                          # PNG bytes


def pubchem_name(smiles):
    """Molecule name from PubChem, or None if not found."""
    url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/Title/TXT"
    try:
        response = requests.get(url, params={"smiles": smiles}, timeout=10)
        response.raise_for_status()
        return response.text.strip().splitlines()[0]
    except requests.RequestException:
        return None


def odor_probabilities(model, smiles):
    """Predicted probability of each of the 138 odors (pd.Series, sorted descending)."""
    if is_gnn(model):
        X = pd.Series([smiles])
    else:
        X = add_morgan_fp(pd.DataFrame({SMILES_COL: [smiles]}))["morgan"]
    y_ref = pd.DataFrame(columns=LABELS, index=[0])
    return predict_proba_df(model, X, y_ref).iloc[0].sort_values(ascending=False)


def molecule_card(model, smiles, top_n=4):
    """Return all the data needed to display the molecule card.

    For a known molecule (in GoodScents + Leffingwell), each predicted odor is marked as
    confirmed or not, and the real odors the model missed are listed.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}. Please enter a valid SMILES string (e.g. CCO for ethanol).")

    # Known molecule? (present in GoodScents + Leffingwell)
    known = KNOWN.get(Chem.MolToSmiles(mol))
    if known is not None:
        name = known["name"] or pubchem_name(smiles) or "Unknown molecule"
        real_odors = known["odors"]
        status = "known"
    else:
        name = pubchem_name(smiles) or "Unknown molecule"
        real_odors = []
        status = "predicted"

    # Previous version (needed the full DATA csv):
    # idx = KNOWN.get(Chem.MolToSmiles(mol))
    # if idx is not None:
    #     row = _data.iloc[idx]
    #     name = row["name"] if pd.notna(row["name"]) else (pubchem_name(smiles) or "Unknown molecule")
    #     real_odors = [o for o in LABELS if row[o] > 0]
    #     status = "known"
    # else:
    #     name = pubchem_name(smiles) or "Unknown molecule"
    #     real_odors = []
    #     status = "predicted"

    # Model prediction: at least top_n bars, more if the molecule has more real odors
    proba = odor_probabilities(model, smiles)
    n_bars = max(top_n, len(real_odors))
    top = proba.head(n_bars)

    odors = [
        {"odor": odor, "proba": round(float(p), 2), "confirmed": odor in real_odors}
        for odor, p in top.items()
    ]
    missed = [o for o in real_odors if o not in top.index]
    n_found = sum(o["confirmed"] for o in odors)

    # Source sentence
    if status == "known":
        source = ("Odor recorded in GoodScents + Leffingwell, then confirmed by the model."
                  if n_found else
                  "Odor recorded in GoodScents + Leffingwell; the model predicts different notes.")
    else:
        source = "New molecule: odor predicted by the model only."

    # IFRA 51: if the molecule is prohibited, propose molecules with the closest odors
    ifra_name = ifra_status(smiles, IFRA_PROHIBITED)
    alternatives = []
    if ifra_name:
        target_odors = real_odors or list(top.index[:top_n])   # real odors if known, else predicted
        alternatives = odor_alternatives(target_odors, exclude_name=name, top_k=3)

    return {
        "name": name,
        "smiles": smiles,
        "status": status,
        "structure_png": base64.b64encode(draw_structure_png(mol)).decode("utf-8"),
        "odors": odors,
        "real_odors": real_odors,
        "missed": missed,
        "score": f"{n_found} / {len(real_odors)} found" if real_odors else None,
        "source": source,
        "ifra_prohibited": ifra_name,              # IFRA name, or None
        "alternatives": alternatives,              # closest-odor molecules if prohibited, else []
    }


def structure_frame_html(png_base64, size=180):
    """Return the HTML of the dashed frame around the molecule image (no Streamlit needed)."""
    return f"""
    <div style="border: 1.5px dashed {PALETTE["lavender"]}; border-radius: 12px;
                padding: 12px; text-align: center; width: {size + 24}px;">
        <img src="data:image/png;base64,{png_base64}"
             style="width: {size}px; height: {size}px; object-fit: contain;">
    </div>
    """


def odor_bars_html(card):
    """Return the HTML of the odor bars (no Streamlit needed).

    Known molecule: green bar + check mark = confirmed odor, gray bar = not confirmed,
    and the missed odors are shown as dashed chips with the score.
    New molecule: all bars amber (prediction only, nothing to confirm).
    """
    known = card["status"] == "known"
    rows = []
    for o in card["odors"]:
        color = (GREEN if o["confirmed"] else GRAY) if known else AMBER
        check = f'<span style="color:{CHECK};">&#10003;</span>' if o["confirmed"] else "<span></span>"
        rows.append(f"""
        <div style="display:grid; grid-template-columns:110px 1fr 40px 18px; gap:10px;
                    align-items:center; font-size:14px; margin:6px 0;">
            <span>{o["odor"]}</span>
            <div style="height:6px; background:#f0ebe2; border-radius:3px;">
                <div style="width:{o['proba'] * 100:.0f}%; height:6px; background:{color};
                            border-radius:3px;"></div>
            </div>
            <span style="font-family:monospace; font-size:13px; color:#6b6459;
                         text-align:right;">{o["proba"]:.2f}</span>
            {check}
        </div>""")

    missed = ""
    if card["missed"]:
        chips = "".join(
            f'<span style="border:1px dashed #cfc6b4; color:#6b6459; padding:2px 10px; '
            f'border-radius:8px; margin-right:6px;">{m}</span>'
            for m in card["missed"]
        )
        missed = f"""
        <div style="display:flex; align-items:center; flex-wrap:wrap; gap:4px;
                    margin-top:12px; font-size:13px;">
            <span style="color:#6b6459; margin-right:6px;">Missed</span>{chips}
            <span style="margin-left:auto; font-family:monospace; color:{CHECK};">{card["score"]}</span>
        </div>"""

    return "".join(rows) + missed


def molecule_card_html(card, image_size=180):
    """Return the HTML of the full molecule card, in the OdorMap palette (no Streamlit needed).

    Transparent outer background, so the card sits directly on the app background.
    Header with the known/predicted badge, structure in a dashed frame on the left,
    name, SMILES, odor bars, missed odors and source sentence on the right.
    """
    p = PALETTE
    known = card["status"] == "known"
    badge_text = "Known" if known else "Predicted"
    badge_bg, badge_fg = ("#EDE4F8", p["purple"]) if known else ("#FDEBDC", "#B85E14")
    mono = "Menlo, Consolas, monospace"

    # IFRA 51 prohibition badge (shown only for prohibited molecules)
    ifra_badge = ""
    if card.get("ifra_prohibited"):
        ifra_badge = (f'<span title="IFRA 51: {card["ifra_prohibited"]}" '
                      f'style="background:#FBE4F1; color:{p["magenta"]}; font-size:17px; '
                      f'padding:6px 18px; border-radius:10px;">Prohibited (IFRA 51)</span>')

    # Odor bars
    rows = []
    for o in card["odors"]:
        color = (GREEN if o["confirmed"] else GRAY) if known else AMBER
        label_color = p["plum"] if (o["confirmed"] or not known) else TEXT_MUTED
        check = (f'<span style="color:{CHECK}; font-size:18px;">&#10003;</span>'
                 if o["confirmed"] else "<span></span>")
        rows.append(f"""
            <div style="display:grid; grid-template-columns:200px minmax(0,1fr) 64px 28px;
                        gap:12px; align-items:center; margin:10px 0;">
                <span style="font-size:20px; color:{label_color};">{o["odor"]}</span>
                <div style="height:10px; background:{TRACK}; border-radius:5px;">
                    <div style="width:{o['proba'] * 100:.0f}%; height:10px; background:{color};
                                border-radius:5px;"></div>
                </div>
                <span style="font-family:{mono}; font-size:18px; color:{TEXT_MUTED};
                             text-align:right;">{o["proba"]:.2f}</span>
                {check}
            </div>""")

    # Missed odors + score (known molecules only)
    missed = ""
    if card.get("missed"):
        chips = "".join(
            f'<span style="border:1.5px dashed {p["lavender"]}; color:{TEXT_MUTED}; padding:4px 14px; '
            f'border-radius:10px; font-size:18px;">{m}</span>'
            for m in card["missed"]
        )
        missed = f"""
            <div style="display:flex; align-items:center; flex-wrap:wrap; gap:10px; margin-top:16px;">
                <span style="color:{TEXT_MUTED}; font-size:18px; margin-right:4px;">Missed</span>
                {chips}
                <span style="margin-left:auto; font-family:{mono}; font-size:18px;
                             color:{CHECK};">{card["score"]}</span>
            </div>"""

    # Alternatives with the closest odors (prohibited molecules only)
    alternatives = ""
    if card.get("alternatives"):
        alt_rows = []
        for a in card["alternatives"]:
            chips = "".join(
                f'<span style="background:{TRACK}; color:{p["plum"]}; padding:2px 10px; '
                f'border-radius:8px; font-size:15px;">{o}</span>'
                for o in a["shared_odors"]
            )
            alt_rows.append(f"""
                <div style="display:grid; grid-template-columns:minmax(0,1fr) 64px; gap:12px;
                            align-items:center; padding:10px 0; border-top:1px solid {TRACK};">
                    <div>
                        <div style="font-size:18px; color:{p["plum"]};">{a["name"]}</div>
                        <div style="font-family:{mono}; font-size:14px; color:{TEXT_MUTED}; margin:2px 0 6px;">{a["smiles"]}</div>
                        <div style="display:flex; flex-wrap:wrap; gap:6px;">{chips}</div>
                    </div>
                    <span style="font-family:{mono}; font-size:18px; color:{p["purple"]};
                                 text-align:right;">{a["similarity"]:.2f}</span>
                </div>""")
        alternatives = f"""
        <div style="margin-top:24px; padding-top:18px; border-top:1.5px dashed {p["lavender"]};">
            <div style="font-size:20px; font-weight:600; color:{p["plum"]};">Alternatives with a similar odor</div>
            <div style="font-size:15px; color:{TEXT_MUTED}; margin:4px 0 10px;">
                Molecules with the closest odors (not prohibited by IFRA 51), ranked by similarity.
            </div>
            {"".join(alt_rows)}
        </div>"""

    return f"""
    <div style="background:transparent; font-family:-apple-system, BlinkMacSystemFont,
                'Segoe UI', Roboto, sans-serif; color:{p["plum"]};">
      <div style="background:{p["bg_paper"]}; border:1px solid {p["lavender"]}; border-radius:14px;
                  padding:24px 28px;">

        <div style="display:flex; justify-content:flex-end; align-items:center; gap:10px; margin-bottom:16px;">
          {ifra_badge}
          <span style="background:{badge_bg}; color:{badge_fg}; font-size:17px; padding:6px 18px;
                       border-radius:10px;">{badge_text}</span>
        </div>

        <div style="display:grid; grid-template-columns:300px minmax(0,1fr); gap:40px;">

          <div style="border:1.5px dashed {p["lavender"]}; border-radius:16px; padding:20px 16px;
                      text-align:center; align-self:start;">
            <img src="data:image/png;base64,{card["structure_png"]}"
                 style="width:{image_size}px; height:{image_size}px; object-fit:contain;">
          </div>

          <div>
            <div style="font-size:32px; font-weight:600; color:{p["plum"]}; margin-bottom:14px;">{card["name"]}</div>
            <div style="background:{p["bg_plot"]}; border:1px solid {TRACK}; border-radius:12px;
                        padding:14px 22px; margin-bottom:18px; font-family:{mono}; font-size:20px;
                        color:{p["plum"]};">{card["smiles"]}</div>
            {"".join(rows)}
            {missed}
            <div style="color:{TEXT_MUTED}; font-size:18px; line-height:1.5; margin-top:18px;">{card["source"]}</div>
          </div>

        </div>
        {alternatives}
      </div>
    </div>
    """
