"""
wt_plots.py - Figures for the Walktrap results (run AFTER wt_script.py)
Reads : results_walktrap/{sweep_steps, dendrogram_cut, communities_summary, node_communities}.csv
Writes: results_walktrap/figures/
  01 walk-length sweep + dendrogram cut     02 top communities (size + cohesion)
  03 communities x games heatmap            04 behavioural profile (hours vs recommendation)
  05 meta-graph of the communities          06 community size distribution
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from wt_common import RES, FIG, REVIEWS_FILE, EDGES_FILE, CSV_KW

TOP_N = 15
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


# ------------------------------------------------ 01 sweep + dendrogram cut
def plot_sweep(sweep, cut, chosen):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    a1 = ax[0]
    a1.plot(sweep.steps, sweep.modularity, "o-", color="#1f77b4")
    a1.set_xlabel("Walk length (steps)"); a1.set_ylabel("Modularity Q", color="#1f77b4")
    a2 = a1.twinx()
    a2.plot(sweep.steps, sweep.n_communities, "s--", color="#d62728")
    a2.set_ylabel("Number of communities", color="#d62728"); a2.spines["right"].set_visible(True)
    a1.axvline(chosen, color="gray", ls=":", label=f"chosen: {chosen}"); a1.legend(loc="upper right")
    a1.set_title("Effect of the walk length (sample of the graph)")
    if cut is not None and len(cut):
        ax[1].semilogx(cut.n_communities, cut.modularity, "o-", ms=3)
        best = cut.loc[cut.modularity.idxmax()]
        ax[1].axvline(best.n_communities, color="red", ls="--", label=f"max Q near {int(best.n_communities)} communities")
        ax[1].set_xlabel("Number of communities (dendrogram cut)"); ax[1].set_ylabel("Modularity Q")
        ax[1].legend(); ax[1].set_title("Modularity along the dendrogram")
    else:
        ax[1].axis("off")
    save(fig, "01_sweep_steps.png")


# ------------------------------------------------------ 02 top communities
def plot_top_bar(s):
    t = s.head(TOP_N).iloc[::-1]
    labels = [f"C{c} · {short(first_game(g), 20)}" for c, g in zip(t.community, t.top_games)]
    fig, ax = plt.subplots(figsize=(9, 6))
    lo, hi = t.internal_ratio.min(), t.internal_ratio.max()
    norm = plt.Normalize(lo, hi if hi > lo else lo + 1e-6)
    bars = ax.barh(labels, t.n_users, color=plt.cm.viridis(norm(t.internal_ratio)))
    fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=norm), ax=ax, label="Internal weight / total weight")
    ax.set_xlabel("Number of users"); ax.set_title(f"Top {TOP_N} communities (colour = cohesion)")
    for b, v in zip(bars, t.n_users):
        ax.text(v, b.get_y() + b.get_height() / 2, f" {v}", va="center", fontsize=8)
    save(fig, "02_top_communities.png")


# ------------------------------------------------ 03 communities x games
def plot_game_heatmap(nodes, s):
    rev = pd.read_csv(REVIEWS_FILE, usecols=["username", "game_name"], **CSV_KW).dropna(subset=["username"])
    rev["username"] = rev["username"].astype(str).str.strip()
    rev = rev.drop_duplicates(["username", "game_name"])
    d = rev.merge(nodes, left_on="username", right_on="user")
    top_comms = s.head(TOP_N).community.tolist()
    users_per = nodes.groupby("community").size()
    share = (d[d.community.isin(top_comms)].groupby(["community", "game_name"]).size()
             .unstack(fill_value=0).div(users_per.loc[top_comms], axis=0))
    games = share.var().nlargest(22).index                      # most discriminating games
    share = share.loc[top_comms, games]
    fig, ax = plt.subplots(figsize=(12, 7))
    im = ax.imshow(share.values * 100, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(games))); ax.set_xticklabels([short(x, 24) for x in games], rotation=60, ha="right")
    ax.set_yticks(range(len(top_comms))); ax.set_yticklabels([f"C{c}" for c in top_comms])
    fig.colorbar(im, label="% of the community's users who played the game")
    ax.set_title("Communities × most discriminating games")
    save(fig, "03_heatmap_communities_games.png")


# --------------------------------------------- 04 behavioural profile
def plot_bubbles(s, min_users=200):
    big = s[s.n_users >= min_users]
    if len(big) < 10:
        big = s.head(40)
    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(big.mean_hours, big.recommend_rate * 100, s=big.n_users / 6,
                    c=big.mean_helpful, cmap="plasma", alpha=0.7, edgecolor="k", lw=0.4)
    fig.colorbar(sc, label="Mean 'helpful'")
    for _, r in big.nlargest(12, "n_users").iterrows():
        ax.annotate(f"C{int(r.community)}", (r.mean_hours, r.recommend_rate * 100), fontsize=8)
    extremes = pd.concat([big.nlargest(2, "mean_hours"), big.nsmallest(2, "recommend_rate"),
                          big.nlargest(1, "recommend_rate")]).drop_duplicates("community")
    for _, r in extremes.iterrows():
        ax.annotate(short(first_game(r.top_games), 18), (r.mean_hours, r.recommend_rate * 100),
                    xytext=(5, -10), textcoords="offset points", fontsize=7, color="dimgray")
    ax.set_xlabel("Mean hours played"); ax.set_ylabel("Recommendation rate (%)")
    ax.set_title("Behavioural profile of the communities (size = number of users)")
    save(fig, "04_behavioural_profile.png")


# ------------------------------------------------------- 05 meta-graph
def plot_meta_graph(nodes, s):
    e = pd.read_csv(EDGES_FILE, **CSV_KW).dropna(subset=["source", "target", "weight"])
    e["source"] = e["source"].astype(str).str.strip(); e["target"] = e["target"].astype(str).str.strip()
    e["weight"] = pd.to_numeric(e["weight"], errors="coerce")
    cm = dict(zip(nodes.user, nodes.community))
    e["cu"] = e.source.map(cm); e["cv"] = e.target.map(cm)
    ext = e.dropna(subset=["cu", "cv", "weight"])
    ext = ext[ext.cu != ext.cv]
    agg = (ext.assign(a=np.minimum(ext.cu, ext.cv).astype(int), b=np.maximum(ext.cu, ext.cv).astype(int))
              .groupby(["a", "b"])["weight"].sum().reset_index())
    keep = s.head(40).community.tolist()
    agg = agg[agg.a.isin(keep) & agg.b.isin(keep)]
    agg = agg[agg.weight >= agg.weight.quantile(0.60)]           # strongest 40% of the links
    H = nx.Graph()
    H.add_weighted_edges_from(zip(agg.a, agg.b, agg.weight))
    lay = nx.spring_layout(H, weight="weight", seed=1, k=1.5 / np.sqrt(max(H.number_of_nodes(), 1)), iterations=200)
    comms = list(H.nodes)
    size = s.set_index("community").n_users; hours = s.set_index("community").mean_hours
    fig, ax = plt.subplots(figsize=(10, 8))
    wmax = agg.weight.max()
    for x, y, w in zip(agg.a, agg.b, agg.weight):
        p, q = lay[x], lay[y]
        ax.plot([p[0], q[0]], [p[1], q[1]], color="gray", alpha=0.25, lw=0.3 + 4 * w / wmax, zorder=1)
    xy = np.array([lay[c] for c in comms])
    sc = ax.scatter(xy[:, 0], xy[:, 1], s=[size[c] / 2 for c in comms], c=[hours[c] for c in comms],
                    cmap="viridis", edgecolor="k", lw=0.5, zorder=2)
    fig.colorbar(sc, label="Mean hours played")
    for c in comms:
        if size[c] >= size.head(40).median():
            ax.text(*lay[c], f"C{c}", ha="center", va="center", fontsize=8, color="white", weight="bold")
    ax.axis("off")
    ax.set_title("Meta-graph: 40 largest communities (edges = strongest inter-community links)")
    save(fig, "05_meta_graph.png")


# ------------------------------------------------ 06 size distribution
def plot_sizes(nodes):
    sizes = np.sort(nodes.groupby("community").size().values)[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].bar(range(min(30, len(sizes))), sizes[:30], color="#4c72b0")
    ax[0].set_xlabel("community (ranked by size)"); ax[0].set_ylabel("users")
    ax[0].set_title(f"30 largest communities (of {len(sizes)})")
    ax[1].loglog(np.arange(1, len(sizes) + 1), sizes, ".")
    ax[1].set_xlabel("rank"); ax[1].set_ylabel("users"); ax[1].set_title("Size distribution (log-log)")
    ax[1].grid(alpha=0.3)
    save(fig, "06_size_distribution.png")


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    needed = ["sweep_steps.csv", "communities_summary.csv", "node_communities.csv"]
    missing = [f for f in needed if not (RES / f).exists()]
    if missing:
        raise SystemExit(f"Missing files in {RES}: {missing}\n-> run  python wt_script.py  first")
    sweep = pd.read_csv(RES / "sweep_steps.csv")
    cut = pd.read_csv(RES / "dendrogram_cut.csv") if (RES / "dendrogram_cut.csv").exists() else None
    chosen = int((RES / "chosen_steps.txt").read_text())
    s = pd.read_csv(RES / "communities_summary.csv", **CSV_KW).sort_values("n_users", ascending=False)
    for c in ["community", "n_users"]:
        s[c] = pd.to_numeric(s[c])
    for c in ["mean_hours", "recommend_rate", "mean_helpful", "internal_ratio"]:
        s[c] = pd.to_numeric(s[c], errors="coerce")
    nodes = pd.read_csv(RES / "node_communities.csv", **CSV_KW)
    nodes["user"] = nodes["user"].astype(str).str.strip()
    nodes["community"] = pd.to_numeric(nodes["community"])
    print("Generating figures...")
    plot_sweep(sweep, cut, chosen)
    plot_top_bar(s)
    plot_game_heatmap(nodes, s)
    plot_bubbles(s)
    plot_meta_graph(nodes, s)
    plot_sizes(nodes)
    print("Done.")
