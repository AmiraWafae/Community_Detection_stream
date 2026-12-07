"""
plots.py - Visualisation des résultats Leiden (à lancer APRÈS script.py)
Lit : results/{sweep_gamma, communities_summary, node_communities}.csv
      data/reduced_ds.csv et data/user_network_edges.csv
Écrit : results/figures/  (5 figures)
  01 balayage de γ            02 top communautés (taille + cohésion)
  03 communautés × jeux       04 profil comportemental (heures vs recommandation)
  05 méta-graphe des communautés

Dépendances : pip install matplotlib pandas numpy python-igraph
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def find_data_dir() -> Path:
    """Remonte l'arborescence jusqu'à trouver un dossier data/ contenant reduced_ds.csv."""
    here = Path(__file__).resolve().parent
    for p in [here, *here.parents]:
        for cand in (p / "data", p / "Community_Detection_stream" / "data"):
            if (cand / "reduced_ds.csv").exists():
                return cand
    raise SystemExit("Dossier 'data' contenant reduced_ds.csv introuvable (au-dessus de ce script).")


DATA_DIR = find_data_dir()
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = RES / "figures"; FIG.mkdir(parents=True, exist_ok=True)
REVIEWS = DATA_DIR / "reduced_ds.csv"
EDGES = DATA_DIR / "user_network_edges.csv"

TOP_N = 15          # nb de communautés affichées dans les graphiques "top"
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})


def short(name, n=22):
    name = str(name)
    return name if len(name) <= n else name[: n - 1] + "…"


def first_game(s):
    return str(s).split(" | ")[0]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("  ->", FIG / name)


# ============================================================ 1) gamma sweep
def plot_sweep(sweep):
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(sweep.gamma, sweep.modularity, "o-", color="#1f77b4")
    ax1.set_xlabel("Paramètre de résolution γ")
    ax1.set_ylabel("Modularité Q", color="#1f77b4")
    ax1.set_ylim(sweep.modularity.min() - 0.002, sweep.modularity.max() + 0.002)
    ax2 = ax1.twinx()
    ax2.plot(sweep.gamma, sweep.n_communities, "s--", color="#d62728")
    ax2.set_ylabel("Nombre de communautés", color="#d62728")
    ax2.spines["right"].set_visible(True)
    ax1.set_title("Effet de γ : Q stable, nombre de communautés croissant")
    save(fig, "01_sweep_gamma.png")


# ============================================================ 3) top barplot
def plot_top_bar(s):
    t = s.head(TOP_N).iloc[::-1]
    labels = [f"C{c} · {short(first_game(g), 20)}" for c, g in zip(t.community, t.top_games)]
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(labels, t.n_users, color=plt.cm.viridis(t.internal_ratio))
    sm = plt.cm.ScalarMappable(cmap="viridis",
                               norm=plt.Normalize(t.internal_ratio.min(), t.internal_ratio.max()))
    fig.colorbar(sm, ax=ax, label="Ratio poids interne / total")
    ax.set_xlabel("Nombre d'utilisateurs")
    ax.set_title(f"Top {TOP_N} communautés (couleur = cohésion)")
    for b, v in zip(bars, t.n_users):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v}", va="center", fontsize=8)
    save(fig, "02_top_communautes.png")


# ============================== 5) bulles : heures vs recommandation (profil)
def plot_bubbles(s):
    big = s[s.n_users >= 200]
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(big.mean_hours, big.recommend_rate * 100, s=big.n_users / 6,
                    c=big.mean_helpful, cmap="plasma", alpha=0.7, edgecolor="k", lw=0.4)
    fig.colorbar(sc, label="Moyenne 'helpful'")
    for _, r in big.nlargest(12, "n_users").iterrows():
        ax.annotate(f"C{int(r.community)}", (r.mean_hours, r.recommend_rate * 100), fontsize=8)
    for _, r in pd.concat([big.nlargest(2, "mean_hours"), big.nsmallest(2, "recommend_rate"),
                           big.nlargest(1, "recommend_rate")]).drop_duplicates("community").iterrows():
        ax.annotate(short(first_game(r.top_games), 18), (r.mean_hours, r.recommend_rate * 100),
                    xytext=(5, -10), textcoords="offset points", fontsize=7, color="dimgray")
    ax.set_xlabel("Heures de jeu moyennes"); ax.set_ylabel("Taux de recommandation (%)")
    ax.set_title("Profil comportemental des communautés (taille = nb d'utilisateurs)")
    save(fig, "04_profil_comportemental.png")


# ============================ 7) heatmap communautés x jeux (part d'utilisateurs)
def plot_game_heatmap(nodes, s):
    if not REVIEWS.exists():
        print("  (reduced_ds.csv introuvable : graphique 03 ignoré)"); return
    rev = pd.read_csv(REVIEWS, usecols=["username", "game_name", "hours_played"]).dropna(subset=["username"])
    rev["username"] = rev["username"].astype(str).str.strip()
    rev = rev.drop_duplicates(["username", "game_name"])
    d = rev.merge(nodes, left_on="username", right_on="user")

    top_comms = s.head(TOP_N).community.tolist()
    sub = d[d.community.isin(top_comms)]
    # part d'utilisateurs de la communauté ayant un avis sur le jeu
    users_per = nodes.groupby("community").size()
    share = (sub.groupby(["community", "game_name"]).size().unstack(fill_value=0)
             .div(users_per.loc[top_comms], axis=0))
    # on garde les jeux les plus discriminants (variance entre communautés)
    games = share.var().nlargest(22).index
    share = share.loc[top_comms, games]

    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(share.values * 100, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(games))); ax.set_xticklabels([short(g, 24) for g in games], rotation=60, ha="right")
    ax.set_yticks(range(len(top_comms))); ax.set_yticklabels([f"C{c}" for c in top_comms])
    fig.colorbar(im, label="% d'utilisateurs de la communauté ayant joué au jeu")
    ax.set_title("Communautés × jeux les plus discriminants")
    save(fig, "03_heatmap_communautes_jeux.png")


# =========================== 9) graphe des communautés (méta-graphe)
def plot_meta_graph(nodes, s):
    if not EDGES.exists():
        print("  (user_network_edges.csv introuvable : graphique 05 ignoré)"); return
    import igraph as ig
    e = pd.read_csv(EDGES).dropna(subset=["source", "target", "weight"])
    e["source"] = e["source"].astype(str).str.strip(); e["target"] = e["target"].astype(str).str.strip()
    cm = dict(zip(nodes.user, nodes.community))
    e["cu"] = e.source.map(cm); e["cv"] = e.target.map(cm)
    e = e.dropna(subset=["cu", "cv"])
    ext = e[e.cu != e.cv].copy()
    a = np.minimum(ext.cu, ext.cv).astype(int); b = np.maximum(ext.cu, ext.cv).astype(int)
    agg = ext.assign(a=a, b=b).groupby(["a", "b"])["weight"].sum().reset_index()

    keep = s.head(40).community.tolist()                          # 40 plus grandes communautés
    agg = agg[agg.a.isin(keep) & agg.b.isin(keep)]
    agg = agg[agg.weight >= agg.weight.quantile(0.60)]          # on garde les 40% liens les plus forts
    comms = sorted(set(agg.a) | set(agg.b))
    idx = {c: i for i, c in enumerate(comms)}
    g = ig.Graph(n=len(comms), edges=[(idx[x], idx[y]) for x, y in zip(agg.a, agg.b)])
    lay = np.array(g.layout_fruchterman_reingold(weights=agg.weight.tolist()).coords)

    size = s.set_index("community").n_users
    hours = s.set_index("community").mean_hours
    fig, ax = plt.subplots(figsize=(10, 8))
    wmax = agg.weight.max()
    for x, y, w in zip(agg.a, agg.b, agg.weight):
        p, q = lay[idx[x]], lay[idx[y]]
        ax.plot([p[0], q[0]], [p[1], q[1]], color="gray", alpha=0.25, lw=0.3 + 4 * w / wmax, zorder=1)
    sc = ax.scatter(lay[:, 0], lay[:, 1], s=[size[c] / 2 for c in comms], c=[hours[c] for c in comms],
                    cmap="viridis", edgecolor="k", lw=0.5, zorder=2)
    fig.colorbar(sc, label="Heures de jeu moyennes")
    for c in comms:
        if size[c] >= 1000:
            ax.text(*lay[idx[c]], f"C{c}", ha="center", va="center", fontsize=8, color="white", weight="bold")
    ax.axis("off")
    ax.set_title("Méta-graphe : 40 plus grandes communautés (arêtes = liens inter-communautés les plus forts)")
    save(fig, "05_meta_graphe.png")


# =================================================================== main
if __name__ == "__main__":
    needed = ["sweep_gamma.csv", "communities_summary.csv", "node_communities.csv"]
    missing = [f for f in needed if not (RES / f).exists()]
    if missing:
        raise SystemExit(f"Fichiers manquants dans {RES} : {missing}\n"
                         "-> Lancez d'abord :  python script.py   (ou python run_all.py)")
    sweep = pd.read_csv(RES / "sweep_gamma.csv")
    s = pd.read_csv(RES / "communities_summary.csv").sort_values("n_users", ascending=False)
    nodes = pd.read_csv(RES / "node_communities.csv")
    nodes["user"] = nodes["user"].astype(str).str.strip()
    print("Génération des figures...")
    plot_sweep(sweep)
    plot_top_bar(s)
    plot_game_heatmap(nodes, s)
    plot_bubbles(s)
    plot_meta_graph(nodes, s)
    print("Terminé.")