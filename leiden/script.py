"""
TP2 FDMS - Caractériser et détecter les communautés dans les réseaux sociaux
Dataset : avis Steam (reduced_ds.csv)  ->  réseau utilisateur-utilisateur
Algorithme : Leiden (leidenalg / igraph)
"""
from pathlib import Path
import ast
import igraph as ig
import leidenalg as la
import numpy as np
import pandas as pd
import scipy.sparse as sp


def find_data_dir() -> Path:
    """Remonte l'arborescence jusqu'à trouver un dossier data/ contenant reduced_ds.csv."""
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        for cand in (p / "data", p / "Community_Detection_stream" / "data"):
            if (cand / "reduced_ds.csv").exists():
                return cand
    raise SystemExit("Dossier 'data' contenant reduced_ds.csv introuvable (au-dessus de ce script).")

DATA_DIR = find_data_dir()
DATA = str(DATA_DIR / "reduced_ds.csv")
EDGES_FILE = str(DATA_DIR / "user_network_edges.csv")   # si présent, utilisé tel quel
OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)

MIN_GAMES_PER_USER = 5     # on garde les utilisateurs actifs (>= 5 jeux)
MIN_SHARED_GAMES = 3       # arête si >= 3 jeux en commun


# ---------------------------------------------------------------- 1) Données
def load_reviews(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["username"]).copy()
    df["username"] = df["username"].astype(str).str.strip()
    df = df[df["username"] != ""]
    # un utilisateur = un avis par jeu (on garde le plus d'heures jouées)
    df = (df.sort_values("hours_played", ascending=False)
            .drop_duplicates(["username", "game_key"]))
    return df


# ------------------------------------------------- 2) Construction du réseau
def build_user_edges(df: pd.DataFrame) -> pd.DataFrame:
    """Projection du graphe biparti utilisateur-jeu sur les utilisateurs.
    poids = similarité cosinus = nb_jeux_communs / sqrt(n_i * n_j)"""
    cnt = df.groupby("username")["game_key"].nunique()
    users = cnt[cnt >= MIN_GAMES_PER_USER].index
    d = df[df["username"].isin(users)]

    u_cat = pd.Categorical(d["username"]); g_cat = pd.Categorical(d["game_key"])
    B = sp.csr_matrix((np.ones(len(d)), (u_cat.codes, g_cat.codes)),
                      shape=(len(u_cat.categories), len(g_cat.categories)))
    shared = (B @ B.T).tocoo()                       # nb de jeux en commun
    deg = np.asarray(B.sum(axis=1)).ravel()

    mask = (shared.row < shared.col) & (shared.data >= MIN_SHARED_GAMES)
    i, j, s = shared.row[mask], shared.col[mask], shared.data[mask]
    w = s / np.sqrt(deg[i] * deg[j])
    names = np.array(u_cat.categories)
    return pd.DataFrame({"source": names[i], "target": names[j],
                         "weight": w, "shared_games": s.astype(int)})


def load_and_clean_edges(edges: pd.DataFrame) -> pd.DataFrame:
    df = edges.dropna(subset=["source", "target", "weight"]).copy()
    df = df[df["source"] != df["target"]]
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df = df.dropna(subset=["weight"])
    return df.groupby(["source", "target"], as_index=False)["weight"].mean()


def build_igraph_from_edges(edges_df: pd.DataFrame) -> ig.Graph:
    nodes = pd.Index(pd.concat([edges_df["source"], edges_df["target"]]).unique())
    idx = {n: k for k, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), directed=False)
    g.vs["name"] = nodes.tolist()
    g.add_edges([(idx[u], idx[v]) for u, v in zip(edges_df["source"], edges_df["target"])])
    g.es["weight"] = edges_df["weight"].tolist()
    return g


# ------------------------------------------------------------------ 3) Leiden
def run_leiden_sweep(g, gammas, seed=42):
    results = {}
    for gamma in gammas:
        part = la.find_partition(g, la.RBConfigurationVertexPartition,
                                 weights="weight", resolution_parameter=gamma,
                                 seed=seed)
        # modularité standard (gamma=1) pour comparer les partitions
        q = g.modularity(part.membership, weights="weight")
        results[gamma] = {"partition": part, "n_communities": len(part), "modularity": q}
        print(f"gamma={gamma:.2f} | communautés={len(part)} | modularité Q={q:.4f}")
    return results


# ------------------------------------------------------ 4) Caractérisation
def structural_summary(g, edges_df, membership):
    node_comm = pd.DataFrame({"user": g.vs["name"], "community": membership})
    cm = dict(zip(node_comm["user"], node_comm["community"]))
    e = edges_df.copy()
    e["cu"] = e["source"].map(cm); e["cv"] = e["target"].map(cm)
    internal = e[e.cu == e.cv]
    external = e[e.cu != e.cv]

    s = pd.DataFrame({"n_users": node_comm.groupby("community").size()})
    s["internal_edges"] = internal.groupby("cu").size()
    s["internal_weight"] = internal.groupby("cu")["weight"].sum()
    ext_w = (external.groupby("cu")["weight"].sum()
             .add(external.groupby("cv")["weight"].sum(), fill_value=0))
    s["external_weight"] = ext_w
    s = s.fillna(0)
    s["internal_ratio"] = s.internal_weight / (s.internal_weight + s.external_weight).replace(0, np.nan)
    return node_comm, s.sort_values("n_users", ascending=False)


def content_profile(node_comm, reviews, top_n=5):
    """Profil de chaque communauté : jeux, genres, heures, taux de recommandation."""
    d = reviews.merge(node_comm, left_on="username", right_on="user")
    d["recommended"] = (d["recommendation"] == "Recommended").astype(int)
    d["genre_list"] = d["genre"].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else [])

    rows = []
    for c, grp in d.groupby("community"):
        top_games = grp["game_name"].value_counts().head(top_n)
        top_genres = grp.explode("genre_list")["genre_list"].value_counts().head(top_n)
        rows.append({
            "community": c,
            "mean_hours": grp["hours_played"].mean(),
            "median_hours": grp["hours_played"].median(),
            "recommend_rate": grp["recommended"].mean(),
            "mean_review_len": grp["review_len"].mean(),
            "mean_helpful": grp["helpful"].mean(),
            "top_games": " | ".join(top_games.index),
            "top_genres": " | ".join(top_genres.index),
        })
    return pd.DataFrame(rows).set_index("community")


def distinctive_games(node_comm, reviews, top_n=5):
    """Jeux sur-représentés (lift) dans chaque communauté vs. le réseau entier."""
    d = reviews.merge(node_comm, left_on="username", right_on="user")
    glob = d["game_name"].value_counts(normalize=True)
    out = {}
    for c, grp in d.groupby("community"):
        loc = grp["game_name"].value_counts(normalize=True)
        lift = (loc / glob.reindex(loc.index))[grp["game_name"].value_counts()[loc.index] >= 20]
        out[c] = " | ".join(lift.sort_values(ascending=False).head(top_n).index)
    return pd.Series(out, name="distinctive_games")


# ------------------------------------------------------------------- main
if __name__ == "__main__":
    reviews = load_reviews(DATA)
    print(f"Avis : {len(reviews)} | utilisateurs : {reviews.username.nunique()} "
          f"| jeux : {reviews.game_key.nunique()}")

    if Path(EDGES_FILE).exists():
        # fichier fourni : colonnes source, target, weight
        print(f"Lecture de {EDGES_FILE}")
        edges_df = load_and_clean_edges(pd.read_csv(EDGES_FILE))
    else:
        edges_df = load_and_clean_edges(build_user_edges(reviews))
        edges_df.to_csv(EDGES_FILE, index=False)
    g = build_igraph_from_edges(edges_df)
    print(f"Graphe : {g.vcount()} noeuds, {g.ecount()} arêtes, "
          f"densité={g.density():.4f}, composantes={len(g.connected_components())}")

    sweep = run_leiden_sweep(g, gammas=[0.5, 0.8, 1.0, 1.2, 1.5, 2.0])
    pd.DataFrame([{"gamma": k, "n_communities": v["n_communities"], "modularity": v["modularity"]}
                  for k, v in sweep.items()]).to_csv(OUT / "sweep_gamma.csv", index=False)

    best_gamma = 1.0
    membership = sweep[best_gamma]["partition"].membership
    node_comm, struct = structural_summary(g, edges_df, membership)
    prof = content_profile(node_comm, reviews)
    dist = distinctive_games(node_comm, reviews)
    summary = struct.join(prof).join(dist)

    node_comm.to_csv(OUT / "node_communities.csv", index=False)
    summary.to_csv(OUT / "communities_summary.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print("\nTop 10 communautés :")
    print(summary.head(10)[["n_users", "internal_ratio", "mean_hours",
                            "recommend_rate", "top_games", "distinctive_games"]])