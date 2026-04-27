"""
Scam GNN — Explainability via GNNExplainer
===========================================
Input  : a phone number (as it appears in nodes.csv)
Output : human-readable explanation of WHY the model flagged it,
         covering:
           1. Prediction confidence
           2. Top node features driving the decision
           3. Most influential neighbour edges (subgraph mask)
           4. Neighbourhood risk profile (scam neighbours, hop stats)
           5. Plain-English verdict summary
           6. Optional: saves a subgraph visualisation PNG

Usage
-----
    python explain_scam_gnn.py --phone 60123456789
    python explain_scam_gnn.py --phone 60123456789 --plot --plot_path report.png
    python explain_scam_gnn.py --phone 60123456789 --json_out explanation.json

Dependencies
------------
    pip install torch torch_geometric scikit-learn pandas numpy matplotlib networkx
"""

import sys
import json
import argparse
import textwrap
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv, BatchNorm
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.utils import to_undirected, k_hop_subgraph

from sklearn.preprocessing import StandardScaler

# ─────────────────────────────────────────────────────────────────────────────
# Constants (must match train_scam_gnn.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

NODE_FEAT_COLS = [
    "degree", "unique_contacts", "total_calls", "total_sms",
    "avg_duration", "reciprocity", "burstiness", "clustering_coeff",
    "neighbor_degree_mean", "scam_neighbor_ratio_1hop",
    "scam_edge_frac_1hop", "scam_count_2hop", "scam_ratio_2hop",
    "nearest_scam_dist_2hop", "khop_density_2hop",
]

EDGE_FEAT_COLS = [
    "call_count", "avg_duration", "reciprocity",
    "response_delay", "sms_count",
]

# Human-readable descriptions for every node feature
NODE_FEAT_DESCRIPTIONS = {
    "degree":                   "number of direct contacts",
    "unique_contacts":          "number of unique phone numbers contacted",
    "total_calls":              "total call volume",
    "total_sms":                "total SMS volume",
    "avg_duration":             "average call duration (seconds)",
    "reciprocity":              "fraction of calls that were reciprocated",
    "burstiness":               "burstiness of calling behaviour (high = irregular spikes)",
    "clustering_coeff":         "local clustering of contact network",
    "neighbor_degree_mean":     "average connectivity of direct neighbours",
    "scam_neighbor_ratio_1hop": "fraction of direct neighbours flagged as scam",
    "scam_edge_frac_1hop":      "fraction of direct edges labelled as scam edges",
    "scam_count_2hop":          "number of scam nodes within 2 hops",
    "scam_ratio_2hop":          "fraction of scam nodes within 2 hops",
    "nearest_scam_dist_2hop":   "hop distance to the nearest known scam node",
    "khop_density_2hop":        "density of the 2-hop neighbourhood subgraph",
}

EDGE_FEAT_DESCRIPTIONS = {
    "call_count":     "number of calls on this link",
    "avg_duration":   "average duration of calls on this link",
    "reciprocity":    "whether calls were returned on this link",
    "response_delay": "average delay before responding",
    "sms_count":      "number of SMS messages on this link",
}

# Features where a LOW value is the suspicious direction
LOW_SUSPICIOUS_FEATURES = {"reciprocity", "clustering_coeff", "avg_duration"}


# ─────────────────────────────────────────────────────────────────────────────
# Model definition  (identical to train_scam_gnn.py — self-contained copy)
# ─────────────────────────────────────────────────────────────────────────────

class EdgeAttrEncoder(nn.Module):
    """Project edge features to node-level messages."""

    def __init__(self, edge_dim: int, hidden_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, edge_attr):
        return self.proj(edge_attr)


class ScamGNN(nn.Module):
    """3-layer GraphSAGE with edge feature injection, BN, skip connections."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        dropout: float  = 0.3,
        edge_dim: int   = 5,
    ):
        super().__init__()
        self.dropout    = dropout
        self.num_layers = num_layers
        self.edge_encoder = EdgeAttrEncoder(edge_dim, hidden_dim)

        self.convs = nn.ModuleList()
        self.bns   = nn.ModuleList()
        self.skips = nn.ModuleList()

        dims = [in_dim] + [hidden_dim] * num_layers
        for i in range(num_layers):
            self.convs.append(SAGEConv(dims[i], dims[i + 1]))
            self.bns.append(BatchNorm(dims[i + 1]))
            self.skips.append(
                nn.Linear(dims[i], dims[i + 1], bias=False)
                if dims[i] != dims[i + 1] else nn.Identity()
            )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, x, edge_index, edge_attr=None):
        if edge_attr is not None:
            edge_emb = self.edge_encoder(edge_attr)
            dst = edge_index[1]
            node_edge_bias = torch.zeros(
                x.size(0), edge_emb.size(1), device=x.device
            )
            node_edge_bias.scatter_add_(
                0, dst.unsqueeze(1).expand_as(edge_emb), edge_emb
            )
            deg = torch.bincount(dst, minlength=x.size(0)).float().clamp(min=1)
            node_edge_bias = node_edge_bias / deg.unsqueeze(1)
        else:
            node_edge_bias = 0.0

        h = x
        for i, (conv, bn, skip) in enumerate(
            zip(self.convs, self.bns, self.skips)
        ):
            h_new = conv(h, edge_index)
            if i == 0:
                h_new = h_new + node_edge_bias
            h_new = bn(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h_new = h_new + skip(h)
            h = h_new

        return self.head(h)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading  (mirrors train_scam_gnn.py exactly)
# ─────────────────────────────────────────────────────────────────────────────

def load_data(nodes_path: str, edges_path: str) -> Data:
    nodes_df = pd.read_csv(nodes_path)
    edges_df = pd.read_csv(edges_path)

    node_id_to_idx   = {nid: i for i, nid in enumerate(nodes_df["node_id"])}
    idx_to_node_id   = {i: nid for nid, i in node_id_to_idx.items()}
    phone_to_node_id = dict(zip(nodes_df["phone_number"], nodes_df["node_id"]))
    node_id_to_phone = dict(zip(nodes_df["node_id"], nodes_df["phone_number"]))

    x_raw  = nodes_df[NODE_FEAT_COLS].values.astype(np.float32)
    scaler = StandardScaler()
    x      = torch.tensor(scaler.fit_transform(x_raw), dtype=torch.float)
    labels = torch.tensor(nodes_df["label"].values, dtype=torch.long)

    src = edges_df["src"].map(node_id_to_idx).values
    dst = edges_df["dst"].map(node_id_to_idx).values

    edge_attr_raw = edges_df[EDGE_FEAT_COLS].values.astype(np.float32)
    edge_scaler   = StandardScaler()
    edge_attr     = torch.tensor(
        edge_scaler.fit_transform(edge_attr_raw), dtype=torch.float
    )
    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
    edge_index, edge_attr = to_undirected(
        edge_index, edge_attr, num_nodes=x.size(0), reduce="mean"
    )

    data = Data(
        x=x, edge_index=edge_index, edge_attr=edge_attr,
        y=labels, num_nodes=x.size(0),
    )
    data.node_id_to_idx   = node_id_to_idx
    data.idx_to_node_id   = idx_to_node_id
    data.phone_to_node_id = phone_to_node_id
    data.node_id_to_phone = node_id_to_phone
    data.x_raw            = torch.tensor(x_raw, dtype=torch.float)
    data.node_scaler      = scaler
    data.edge_scaler      = edge_scaler
    data.nodes_df         = nodes_df
    data.edges_df         = edges_df
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(
    checkpoint: str,
    in_dim: int,
    edge_dim: int,
    hidden_dim: int = 128,
    num_layers: int = 3,
) -> ScamGNN:
    model = ScamGNN(
        in_dim=in_dim, hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=0.0,        # deterministic inference
        edge_dim=edge_dim,
    ).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    model.eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Phone → node index resolution
# ─────────────────────────────────────────────────────────────────────────────

def resolve_phone(phone: int, data: Data) -> Tuple[int, int]:
    """Returns (node_idx, node_id). Tries phone_number first, then node_id."""
    if phone in data.phone_to_node_id:
        node_id  = data.phone_to_node_id[phone]
        node_idx = data.node_id_to_idx[node_id]
        return node_idx, node_id
    if phone in data.node_id_to_idx:
        return data.node_id_to_idx[phone], phone
    raise ValueError(
        f"Phone number {phone} not found in the dataset.\n"
        f"Verify it appears in the 'phone_number' column of nodes.csv."
    )


# ─────────────────────────────────────────────────────────────────────────────
# GNNExplainer  — returns per-feature and per-edge importance masks
# ─────────────────────────────────────────────────────────────────────────────

def run_gnn_explainer(
    model: ScamGNN,
    data: Data,
    node_idx: int,
    epochs: int = 200,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
        node_feat_mask : [num_node_features]  – importance weight per feature
        edge_mask      : [total_graph_edges]  – importance weight per edge
    """
    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        node_mask_type="attributes",        # per-feature granularity
        edge_mask_type="object",            # per-edge granularity
        model_config=dict(
            mode="multiclass_classification",
            task_level="node",
            return_type="raw",
        ),
    )

    explanation = explainer(
        x          = data.x.to(DEVICE),
        edge_index = data.edge_index.to(DEVICE),
        edge_attr  = data.edge_attr.to(DEVICE),
        index      = node_idx,
    )

    # node_mask shape: [num_nodes, num_features] — take the target row
    node_feat_mask = explanation.node_mask[node_idx].cpu()   # [F]
    edge_mask      = explanation.edge_mask.cpu()             # [E]
    return node_feat_mask, edge_mask


# ─────────────────────────────────────────────────────────────────────────────
# Neighbourhood risk profile
# ─────────────────────────────────────────────────────────────────────────────

def neighbourhood_profile(node_idx: int, data: Data, num_hops: int = 2) -> Dict:
    """Compute raw risk statistics for the k-hop neighbourhood."""
    subset, _, _, _ = k_hop_subgraph(
        node_idx=node_idx, num_hops=num_hops,
        edge_index=data.edge_index, relabel_nodes=False,
    )
    neighbour_idxs  = subset[subset != node_idx].tolist()
    neighbour_labels = data.y[neighbour_idxs].numpy()

    # 1-hop only
    direct_neighbours = set(
        data.edge_index[1][data.edge_index[0] == node_idx].tolist() +
        data.edge_index[0][data.edge_index[1] == node_idx].tolist()
    )
    direct_neighbours.discard(node_idx)
    direct_labels = data.y[list(direct_neighbours)].numpy()

    return {
        "direct_neighbours":  list(direct_neighbours),
        "direct_scam_count":  int((direct_labels == 1).sum()),
        "direct_total":       len(direct_neighbours),
        "direct_scam_ratio":  float((direct_labels == 1).mean()) if len(direct_labels) else 0.0,
        "khop_neighbours":    len(neighbour_idxs),
        "khop_scam_count":    int((neighbour_labels == 1).sum()),
        "khop_scam_ratio":    float((neighbour_labels == 1).mean()) if len(neighbour_labels) else 0.0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Feature ranking
# ─────────────────────────────────────────────────────────────────────────────

def rank_features(
    node_feat_mask: torch.Tensor,
    node_idx: int,
    data: Data,
    top_k: int = 5,
) -> List[Dict]:
    importances = node_feat_mask.abs().numpy()
    raw_vals    = data.x_raw[node_idx].numpy()
    z_scores    = data.x[node_idx].numpy()

    ranked_idxs = np.argsort(importances)[::-1][:top_k]
    results = []
    for i in ranked_idxs:
        feat = NODE_FEAT_COLS[i]
        z    = float(z_scores[i])

        if z > 1.5:
            direction = "above average — increases scam risk"
        elif z < -1.5:
            direction = "below average — may increase scam risk" \
                if feat in LOW_SUSPICIOUS_FEATURES \
                else "below average — decreases scam risk"
        else:
            direction = "near average"

        # override: high scam proximity features are always risk-increasing when elevated
        if feat in ("scam_neighbor_ratio_1hop", "scam_edge_frac_1hop",
                    "scam_count_2hop", "scam_ratio_2hop") and z > 0.5:
            direction = "elevated — strong risk indicator"

        results.append({
            "feature":     feat,
            "description": NODE_FEAT_DESCRIPTIONS[feat],
            "importance":  float(importances[i]),
            "raw_value":   float(raw_vals[i]),
            "z_score":     z,
            "direction":   direction,
        })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Edge ranking
# ─────────────────────────────────────────────────────────────────────────────

def rank_edges(
    edge_mask: torch.Tensor,
    node_idx: int,
    data: Data,
    top_k: int = 5,
) -> List[Dict]:
    """Top-K most influential edges incident on the target node."""
    incident = (data.edge_index[0] == node_idx) | (data.edge_index[1] == node_idx)
    incident_indices = incident.nonzero(as_tuple=True)[0]
    incident_scores  = edge_mask[incident_indices]

    k = min(top_k, len(incident_scores))
    top_local  = incident_scores.abs().topk(k).indices
    top_global = incident_indices[top_local]

    results = []
    for ei in top_global.tolist():
        s = int(data.edge_index[0, ei])
        d = int(data.edge_index[1, ei])
        nb_idx   = d if s == node_idx else s
        nb_nid   = data.idx_to_node_id.get(nb_idx, -1)
        nb_phone = data.node_id_to_phone.get(nb_nid, "unknown")
        is_scam  = bool(data.y[nb_idx].item() == 1)

        raw_ef = data.edge_scaler.inverse_transform(
            data.edge_attr[ei].unsqueeze(0).cpu().numpy()
        )[0]
        edge_vals = {f: float(raw_ef[j]) for j, f in enumerate(EDGE_FEAT_COLS)}

        results.append({
            "edge_index":        ei,
            "neighbour_idx":     nb_idx,
            "neighbour_phone":   nb_phone,
            "is_scam_neighbour": is_scam,
            "importance":        float(edge_mask[ei].abs()),
            **edge_vals,
        })

    return sorted(results, key=lambda r: r["importance"], reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# Plain-English report
# ─────────────────────────────────────────────────────────────────────────────

def build_report(
    phone: int,
    scam_prob: float,
    prediction: int,
    true_label: int,
    top_features: List[Dict],
    top_edges: List[Dict],
    neighbourhood: Dict,
) -> str:
    verdict  = "FLAGGED AS SCAM" if prediction == 1 else "CLASSIFIED AS LEGITIMATE"
    verdict_icon = "WARNING" if prediction == 1 else "CLEAR"
    conf_pct = scam_prob * 100
    gt_str   = "SCAM" if true_label == 1 else "LEGIT"

    W = 72
    sep  = "=" * W
    thin = "-" * W

    lines = [
        sep,
        f"  SCAM DETECTION REPORT",
        f"  Phone    : {phone}",
        f"  Verdict  : [{verdict_icon}]  {verdict}",
        f"  Scam probability : {conf_pct:.1f}%",
        f"  Ground truth     : {gt_str}",
        sep,
        "",
        "  SECTION 1 — TOP BEHAVIOURAL SIGNALS",
        "  (node features ranked by GNNExplainer importance)",
        thin,
        "",
    ]

    for rank, f in enumerate(top_features, 1):
        imp_bar = "█" * int(f["importance"] * 40 / (top_features[0]["importance"] + 1e-9))
        lines += [
            f"  #{rank}  {f['feature']}",
            f"      {f['description']}",
            f"      Value   : {f['raw_value']:.4g}",
            f"      Z-score : {f['z_score']:+.2f}  →  {f['direction']}",
            f"      Importance [{imp_bar:<40}] {f['importance']:.4f}",
            "",
        ]

    lines += [
        "",
        "  SECTION 2 — NEIGHBOURHOOD RISK PROFILE",
        thin,
        "",
        f"  Direct contacts (1-hop)",
        f"    Total            : {neighbourhood['direct_total']}",
        f"    Known scam       : {neighbourhood['direct_scam_count']}  "
        f"({neighbourhood['direct_scam_ratio']:.1%} of direct contacts)",
        "",
        f"  Extended network (2-hop)",
        f"    Total nodes      : {neighbourhood['khop_neighbours']}",
        f"    Known scam nodes : {neighbourhood['khop_scam_count']}  "
        f"({neighbourhood['khop_scam_ratio']:.1%})",
        "",
    ]

    lines += [
        "",
        "  SECTION 3 — MOST INFLUENTIAL COMMUNICATION LINKS",
        "  (edges ranked by GNNExplainer structural importance)",
        thin,
        "",
    ]

    for rank, e in enumerate(top_edges, 1):
        nb_label = "KNOWN SCAM" if e["is_scam_neighbour"] else "legit/unknown"
        imp_bar  = "█" * int(e["importance"] * 40 / (top_edges[0]["importance"] + 1e-9))
        lines += [
            f"  #{rank}  Link to {e['neighbour_phone']}  [{nb_label}]",
            f"      Calls        : {e['call_count']:.0f}",
            f"      Avg duration : {e['avg_duration']:.1f} s",
            f"      SMS count    : {e['sms_count']:.0f}",
            f"      Response lag : {e['response_delay']:.1f} s",
            f"      Reciprocity  : {e['reciprocity']:.3f}",
            f"      Importance   [{imp_bar:<40}] {e['importance']:.4f}",
            "",
        ]

    # ── narrative summary ────────────────────────────────────────────
    lines += [
        "",
        "  SECTION 4 — ANALYST NARRATIVE",
        thin,
        "",
    ]

    top_f  = top_features[0] if top_features else None
    top_e  = top_edges[0]    if top_edges    else None
    scam_nb = neighbourhood["direct_scam_count"]

    if prediction == 1:
        narrative_parts = [
            f"Phone {phone} was flagged as a scam number with {conf_pct:.1f}% confidence.",
        ]
        if top_f:
            narrative_parts.append(
                f"The strongest behavioural signal was '{top_f['feature']}' "
                f"({top_f['description']}), which is {top_f['direction']}."
            )
        if scam_nb > 0:
            narrative_parts.append(
                f"{scam_nb} of its {neighbourhood['direct_total']} direct contacts "
                f"are confirmed scam numbers ({neighbourhood['direct_scam_ratio']:.1%}), "
                f"which is a strong structural indicator."
            )
        if neighbourhood["khop_scam_count"] > 0:
            narrative_parts.append(
                f"Within its 2-hop neighbourhood, {neighbourhood['khop_scam_count']} "
                f"scam nodes were found ({neighbourhood['khop_scam_ratio']:.1%}), "
                f"indicating embedding in a scam cluster."
            )
        if top_e:
            tag = "to a confirmed scam number" if top_e["is_scam_neighbour"] else "in its local subgraph"
            narrative_parts.append(
                f"The most structurally important edge is the link "
                f"to {top_e['neighbour_phone']} ({tag}), "
                f"with {top_e['call_count']:.0f} calls and "
                f"avg duration {top_e['avg_duration']:.1f}s."
            )
        narrative_parts.append(
            "RECOMMENDATION: Escalate for manual review and consider blocking."
        )
    else:
        narrative_parts = [
            f"Phone {phone} was classified as legitimate "
            f"(scam probability: {conf_pct:.1f}%).",
            f"Its behavioural metrics are broadly within normal ranges. "
            f"It has {scam_nb} confirmed scam contacts out of {neighbourhood['direct_total']} "
            f"direct neighbours ({neighbourhood['direct_scam_ratio']:.1%}), "
            f"which is below the threshold for flagging.",
            "RECOMMENDATION: No immediate action required. Continue monitoring.",
        ]

    narrative = " ".join(narrative_parts)
    for line in textwrap.wrap(narrative, width=W - 4):
        lines.append(f"  {line}")

    lines += ["", sep]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Subgraph visualisation
# ─────────────────────────────────────────────────────────────────────────────

def plot_subgraph(
    node_idx: int,
    data: Data,
    edge_mask: torch.Tensor,
    top_edges: List[Dict],
    phone: int,
    scam_prob: float,
    save_path: str = "explanation_subgraph.png",
    num_hops: int  = 2,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        import networkx as nx
    except ImportError:
        print("[WARN] matplotlib/networkx not installed — skipping plot.")
        return

    subset, sub_ei, _, _ = k_hop_subgraph(
        node_idx=node_idx, num_hops=num_hops,
        edge_index=data.edge_index, relabel_nodes=True,
    )
    original_idxs = subset.tolist()
    # find remapped index of target
    target_new = original_idxs.index(node_idx) if node_idx in original_idxs else 0

    G = nx.DiGraph()
    for new_i, orig_i in enumerate(original_idxs):
        ph = data.node_id_to_phone.get(data.idx_to_node_id.get(orig_i, -1), "?")
        G.add_node(new_i, phone=str(ph),
                   is_target=(orig_i == node_idx),
                   is_scam=(int(data.y[orig_i].item()) == 1))

    top_edge_set = {e["edge_index"] for e in top_edges}

    for ei in range(sub_ei.size(1)):
        s_new, d_new = int(sub_ei[0, ei]), int(sub_ei[1, ei])
        orig_s = original_idxs[s_new]
        orig_d = original_idxs[d_new]
        match  = ((data.edge_index[0] == orig_s) & (data.edge_index[1] == orig_d)).nonzero(as_tuple=True)[0]
        orig_ei = int(match[0]) if len(match) else -1
        w       = float(edge_mask[orig_ei].abs()) if orig_ei >= 0 else 0.05
        G.add_edge(s_new, d_new, weight=w, highlight=(orig_ei in top_edge_set))

    fig, ax = plt.subplots(figsize=(13, 9))
    bg = "#0d1117"
    ax.set_facecolor(bg); fig.patch.set_facecolor(bg)

    pos = nx.spring_layout(G, seed=SEED, k=1.8)

    colours = ["#ff4d4d" if G.nodes[n]["is_target"]
               else "#ff9900" if G.nodes[n]["is_scam"]
               else "#3a8fd1" for n in G.nodes()]
    sizes   = [1000 if G.nodes[n]["is_target"]
               else 600 if G.nodes[n]["is_scam"]
               else 280 for n in G.nodes()]

    nx.draw_networkx_nodes(G, pos, node_color=colours, node_size=sizes, ax=ax, alpha=0.93)

    normal_e = [(u, v) for u, v, d in G.edges(data=True) if not d.get("highlight")]
    top_e_g  = [(u, v) for u, v, d in G.edges(data=True) if d.get("highlight")]
    w_normal  = [G[u][v].get("weight", 0.05) for u, v in normal_e]
    max_w     = max(w_normal + [1e-6])

    nx.draw_networkx_edges(G, pos, edgelist=normal_e,
        edge_color=[f"#{int(60+120*w/max_w):02x}a0cc" for w in w_normal],
        width=[0.4 + 2.0 * w / max_w for w in w_normal],
        alpha=0.45, arrows=True, ax=ax, arrowsize=10, arrowstyle="-|>")
    if top_e_g:
        nx.draw_networkx_edges(G, pos, edgelist=top_e_g,
            edge_color="#ffe033", width=3.2, alpha=0.92,
            arrows=True, ax=ax, arrowsize=15, arrowstyle="-|>")

    nx.draw_networkx_labels(G, pos,
        labels={n: G.nodes[n]["phone"] for n in G.nodes()},
        font_size=5.5, font_color="white", ax=ax)

    legend = [
        mpatches.Patch(color="#ff4d4d", label=f"Target ({phone})"),
        mpatches.Patch(color="#ff9900", label="Confirmed scam neighbour"),
        mpatches.Patch(color="#3a8fd1", label="Legitimate / unknown"),
        mpatches.Patch(color="#ffe033", label="Top influential edges"),
    ]
    ax.legend(handles=legend, loc="upper left",
              facecolor="#1c2030", labelcolor="white", fontsize=8, framealpha=0.8)

    verdict = "FLAGGED" if scam_prob >= 0.5 else "CLEAR"
    ax.set_title(
        f"GNNExplainer — Phone {phone}  |  Scam prob: {scam_prob:.1%}  [{verdict}]  "
        f"| {num_hops}-hop subgraph",
        color="white", fontsize=11, pad=14, fontweight="bold",
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=bg)
    plt.close()
    print(f"\n[OK] Subgraph visualisation saved → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def explain_phone(
    phone: int,
    nodes_path:       str  = "nodes.csv",
    edges_path:       str  = "edges.csv",
    checkpoint:       str  = "best_scam_gnn.pt",
    hidden_dim:       int  = 128,
    num_layers:       int  = 3,
    top_k_feats:      int  = 5,
    top_k_edges:      int  = 5,
    explainer_epochs: int  = 200,
    num_hops:         int  = 3,
    plot:             bool = False,
    plot_path:        str  = "explanation_subgraph.png",
    json_out: Optional[str] = None,
) -> Dict:

    # 1. Load ─────────────────────────────────────────────────────────
    print(f"\n[1/5] Loading dataset …")
    data = load_data(nodes_path, edges_path)

    print(f"[2/5] Loading model from {checkpoint} …")
    model = load_model(
        checkpoint=checkpoint,
        in_dim=data.x.size(1),
        edge_dim=data.edge_attr.size(1),
        hidden_dim=hidden_dim,
        num_layers=num_layers,
    )

    # 2. Resolve phone ────────────────────────────────────────────────
    node_idx, node_id = resolve_phone(phone, data)
    print(f"[3/5] Phone {phone}  →  node_id={node_id}  graph_idx={node_idx}")

    # 3. Predict ──────────────────────────────────────────────────────
    with torch.no_grad():
        logits    = model(data.x.to(DEVICE), data.edge_index.to(DEVICE), data.edge_attr.to(DEVICE))
        probs     = F.softmax(logits, dim=1)
        scam_prob = float(probs[node_idx, 1].item())
        prediction = int(probs[node_idx].argmax().item())
        true_label = int(data.y[node_idx].item())

    print(
        f"      Prediction : {'SCAM' if prediction == 1 else 'LEGIT'}  "
        f"({scam_prob:.1%} scam probability)  |  "
        f"Ground truth: {'SCAM' if true_label == 1 else 'LEGIT'}"
    )

    # 4. GNNExplainer ─────────────────────────────────────────────────
    print(f"[4/5] Running GNNExplainer ({explainer_epochs} epochs) …")
    node_feat_mask, edge_mask = run_gnn_explainer(
        model, data, node_idx, epochs=explainer_epochs
    )

    # 5. Assemble explanation ─────────────────────────────────────────
    print(f"[5/5] Building explanation …")
    top_features  = rank_features(node_feat_mask, node_idx, data, top_k=top_k_feats)
    top_edges_exp = rank_edges(edge_mask, node_idx, data, top_k=top_k_edges)
    neighbourhood = neighbourhood_profile(node_idx, data, num_hops=2)

    report = build_report(
        phone        = phone,
        scam_prob    = scam_prob,
        prediction   = prediction,
        true_label   = true_label,
        top_features = top_features,
        top_edges    = top_edges_exp,
        neighbourhood= neighbourhood,
    )
    print("\n" + report)

    if plot:
        plot_subgraph(
            node_idx  = node_idx,
            data      = data,
            edge_mask = edge_mask,
            top_edges = top_edges_exp,
            phone     = phone,
            scam_prob = scam_prob,
            save_path = plot_path,
            num_hops  = 2,
        )

    result = {
        "phone":       phone,
        "node_id":     node_id,
        "node_idx":    node_idx,
        "true_label":  true_label,
        "prediction":  prediction,
        "scam_prob":   scam_prob,
        "top_features": top_features,
        "top_edges":   [
            {k: v for k, v in e.items() if k != "edge_index"}
            for e in top_edges_exp
        ],
        "neighbourhood": neighbourhood,
    }

    if json_out:
        with open(json_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\n[OK] JSON explanation saved → {json_out}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Explain why a phone number was flagged by the Scam GNN.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--phone",      type=int, required=True,
        help="Phone number to explain (must appear in nodes.csv phone_number column)")
    parser.add_argument("--nodes",      default="nodes.csv")
    parser.add_argument("--edges",      default="edges.csv")
    parser.add_argument("--checkpoint", default="best_scam_gnn.pt")
    parser.add_argument("--hidden_dim", type=int,   default=128)
    parser.add_argument("--num_layers", type=int,   default=3)
    parser.add_argument("--top_k_feats",      type=int, default=5,
        help="Number of top node features to report")
    parser.add_argument("--top_k_edges",      type=int, default=5,
        help="Number of top edges to report")
    parser.add_argument("--explainer_epochs", type=int, default=200,
        help="GNNExplainer optimisation iterations")
    parser.add_argument("--num_hops",   type=int,   default=3,
        help="GNN receptive field depth used during explanation")
    parser.add_argument("--plot",       action="store_true",
        help="Save a subgraph visualisation PNG")
    parser.add_argument("--plot_path",  default="explanation_subgraph.png")
    parser.add_argument("--json_out",   default=None,
        help="Save full structured explanation to this JSON file")
    args = parser.parse_args()

    explain_phone(
        phone            = args.phone,
        nodes_path       = args.nodes,
        edges_path       = args.edges,
        checkpoint       = args.checkpoint,
        hidden_dim       = args.hidden_dim,
        num_layers       = args.num_layers,
        top_k_feats      = args.top_k_feats,
        top_k_edges      = args.top_k_edges,
        explainer_epochs = args.explainer_epochs,
        num_hops         = args.num_hops,
        plot             = args.plot,
        plot_path        = args.plot_path,
        json_out         = args.json_out,
    )