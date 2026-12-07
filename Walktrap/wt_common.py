"""
wt_common.py - shared helpers for the Walktrap pipeline
(wt_script.py -> wt_plots.py -> wt_evaluation.py)

Same data layout as the Leiden scripts:  <some parent folder>/data/reduced_ds.csv
                                         <some parent folder>/data/user_network_edges.csv
Results go to ./results_walktrap/ so the Leiden results are never overwritten.
"""
from pathlib import Path
import ast
import numpy as np
import pandas as pd
import igraph as ig

# Walktrap is memory-hungry (O(n^2) worst case). To try the whole pipeline quickly, set e.g.
# MAX_NODES = 20000 : it then works on a connected piece of the graph (BFS from the best-connected user).
MAX_NODES = None

# Optional graph thinning BEFORE Walktrap (both make it faster and lighter; None = keep everything)
TOP_K = None             # keep, for every user, only his/her TOP_K strongest edges (e.g. 5)
EDGE_MIN_WEIGHT = None   # drop edges whose similarity is below this value (e.g. 0.8)



REVIEWS_FILE = "/home/leticia/Documents/Uni/M2/DataMining/reduced_ds.csv"
EDGES_FILE = "/home/leticia/Documents/Uni/M2/DataMining/user_network_edges.csv"
HERE = Path(__file__).resolve().parent
RES = HERE / "results_walktrap"
FIG = RES / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

# keep_default_na=False: users named "null", "NaN", "NA"... stay real usernames instead of becoming NaN
CSV_KW = dict(encoding="utf-8-sig", keep_default_na=False, na_values=[""])
REVIEW_COLS = ["username", "game_key", "game_name", "hours_played", "recommendation",
               "helpful", "review_len", "genre"]


def parse_list(x):
    """'['RPG', 'Action']' (a list stored as text) -> python list; anything else -> []."""
    if isinstance(x, str) and x.startswith("["):
        try:
            return ast.literal_eval(x)
        except (ValueError, SyntaxError):
            return []
    return []


def load_reviews() -> pd.DataFrame:
    df = pd.read_csv(REVIEWS_FILE, usecols=REVIEW_COLS, **CSV_KW)
    df = df.dropna(subset=["username"]).copy()
    df["username"] = df["username"].astype(str).str.strip()
    df = df[df["username"] != ""]
    for c in ["hours_played", "helpful", "review_len"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.replace(",", "", regex=False), errors="coerce")
    # one review per (user, game): keep the one with most hours
    return df.sort_values("hours_played", ascending=False).drop_duplicates(["username", "game_key"])


def _build(e: pd.DataFrame) -> ig.Graph:
    codes, names = pd.factorize(pd.concat([e["source"], e["target"]]))
    n = len(e)
    g = ig.Graph(n=len(names), edges=list(zip(codes[:n].tolist(), codes[n:].tolist())), directed=False)
    g.vs["name"] = names.tolist()
    g.es["weight"] = e["weight"].tolist()
    return g


def load_graph():
    """Returns (edges_df, igraph.Graph). Self-loops and duplicate edges are cleaned."""
    e = pd.read_csv(EDGES_FILE, **CSV_KW).dropna(subset=["source", "target", "weight"]).copy()
    e["source"] = e["source"].astype(str).str.strip()
    e["target"] = e["target"].astype(str).str.strip()
    e["weight"] = pd.to_numeric(e["weight"], errors="coerce")
    e = e.dropna(subset=["weight"])
    e = e[(e["source"] != "") & (e["target"] != "") & (e["source"] != e["target"])]
    e = e.groupby(["source", "target"], as_index=False)["weight"].mean()
    if EDGE_MIN_WEIGHT:
        e = e[e["weight"] >= EDGE_MIN_WEIGHT]
    if TOP_K:
        both = pd.concat([e.assign(node=e["source"]), e.assign(node=e["target"])])
        both["rank"] = both.groupby("node")["weight"].rank(method="first", ascending=False)
        e = e.loc[both.index[both["rank"] <= TOP_K].unique()]
    g = _build(e)
    if MAX_NODES and g.vcount() > MAX_NODES:
        order = g.bfs(int(np.argmax(g.degree())))[0]
        keep = set(np.array(g.vs["name"])[order[:MAX_NODES]])
        e = e[e["source"].isin(keep) & e["target"].isin(keep)]
        g = _build(e)
    return e, g


def renumber(membership) -> np.ndarray:
    """Relabel communities by decreasing size: community 0 is the largest."""
    mem = np.asarray(membership)
    order = np.argsort(-np.bincount(mem), kind="stable")
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return remap[mem]


def run_walktrap(g: ig.Graph, steps: int):
    """Walktrap with walk length `steps`, cut at the maximum of modularity.
    Returns (dendrogram, membership array with communities numbered by size)."""
    dendro = g.community_walktrap(weights="weight", steps=steps)
    return dendro, renumber(dendro.as_clustering().membership)


def bfs_subgraph(g: ig.Graph, n_nodes: int) -> ig.Graph:
    """Connected sample of about n_nodes users (BFS from the best-connected user)."""
    if g.vcount() <= n_nodes:
        return g
    order = g.bfs(int(np.argmax(g.degree())))[0]
    return g.induced_subgraph(order[:n_nodes])
