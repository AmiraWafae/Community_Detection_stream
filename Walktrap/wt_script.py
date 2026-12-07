"""
wt_script.py - Community detection with Walktrap + characterization of the communities
(counterpart of script.py for Leiden)

Walktrap has no resolution parameter (gamma). Its only parameter is the walk length `steps`,
so the "sweep" is done on `steps`. The algorithm is deterministic (no seed).
Outputs (results_walktrap/): sweep_steps.csv, dendrogram_cut.csv, node_communities.csv,
                             communities_summary.csv
"""
import gc
import time
import numpy as np
import pandas as pd
from wt_common import (RES, load_reviews, load_graph, run_walktrap, parse_list, bfs_subgraph, renumber)

# Walktrap memory/time grow quickly with the walk length, so:
#  - the comparison of walk lengths is done on a connected SAMPLE of the graph (cheap)
#  - the FULL graph is processed once, with the best walk length (capped by MAX_FULL_STEPS)
SWEEP_NODES = 15000              # size of the sample used for the sweep
STEPS_LIST = [2, 3, 4, 5]        # walk lengths compared on the sample
FULL_STEPS = None                # None = best walk length of the sweep; or force a value, e.g. 3
MAX_FULL_STEPS = 4               # safety cap for the full run (raise it only if you have lots of RAM)
MIN_PROFILE_SIZE = 30            # only communities with >= this many users get a content profile


# ------------------------------------------------------ 1) structure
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
    s["external_weight"] = (external.groupby("cu")["weight"].sum()
                            .add(external.groupby("cv")["weight"].sum(), fill_value=0))
    s = s.fillna(0)
    s["internal_ratio"] = s.internal_weight / (s.internal_weight + s.external_weight).replace(0, np.nan)
    return node_comm, s.sort_values("n_users", ascending=False)


# ------------------------------------------------------ 2) content
def _with_genres(d):
    gmap = {x: parse_list(x) for x in d["genre"].unique()}      # parse each distinct string once
    return d.assign(genre_list=d["genre"].map(gmap))


def content_profile(node_comm, reviews, top_n=5):
    d = reviews.merge(node_comm, left_on="username", right_on="user")
    big = node_comm.groupby("community").size()
    d = d[d["community"].isin(big[big >= MIN_PROFILE_SIZE].index)]     # skip tiny communities
    d["recommended"] = (d["recommendation"] == "Recommended").astype(int)
    d = _with_genres(d)
    rows = []
    for c, grp in d.groupby("community"):
        rows.append({
            "community": c,
            "mean_hours": grp["hours_played"].mean(),
            "median_hours": grp["hours_played"].median(),
            "recommend_rate": grp["recommended"].mean(),
            "mean_review_len": grp["review_len"].mean(),
            "mean_helpful": grp["helpful"].mean(),
            "top_games": " | ".join(grp["game_name"].value_counts().head(top_n).index),
            "top_genres": " | ".join(grp.explode("genre_list")["genre_list"].value_counts().head(top_n).index.astype(str)),
        })
    return pd.DataFrame(rows).set_index("community")


def distinctive_games(node_comm, reviews, top_n=5, min_count=20):
    """Games over-represented (lift) in each community compared with the whole network."""
    d = reviews.merge(node_comm, left_on="username", right_on="user")
    glob = d["game_name"].value_counts(normalize=True)
    out = {}
    for c, grp in d.groupby("community"):
        counts = grp["game_name"].value_counts()
        lift = (counts / counts.sum()) / glob.reindex(counts.index)
        out[c] = " | ".join(lift[counts >= min_count].sort_values(ascending=False).head(top_n).index)
    return pd.Series(out, name="distinctive_games")


# ------------------------------------------------------ 3) dendrogram cut
def dendrogram_curve(g, dendro, n_best, n_points=20):
    """Modularity obtained when the dendrogram is cut into k communities."""
    kmax = min(g.vcount(), max(n_best * 20, 100))
    ks = np.unique(np.round(np.geomspace(2, kmax, n_points)).astype(int))
    rows = []
    for k in ks:
        try:
            m = dendro.as_clustering(int(k)).membership
        except Exception:
            continue                                   # a cut that igraph cannot produce
        rows.append({"n_communities": int(k), "modularity": g.modularity(m, weights="weight")})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    reviews = load_reviews()
    print(f"Reviews: {len(reviews)} | users: {reviews.username.nunique()} | games: {reviews.game_key.nunique()}")
    edges_df, g = load_graph()
    print(f"Graph: {g.vcount()} nodes, {g.ecount()} edges, density={g.density():.5f}, "
          f"components={len(g.connected_components())}", flush=True)

    # ---- 1) walk-length sweep on a sample (rows are written as soon as they are computed)
    sample = bfs_subgraph(g, SWEEP_NODES)
    print(f"\nSweep on a sample of {sample.vcount()} nodes / {sample.ecount()} edges")
    rows = []
    for t in STEPS_LIST:
        t0 = time.time()
        _, mem = run_walktrap(sample, t)
        q = sample.modularity(mem.tolist(), weights="weight")
        rows.append({"steps": t, "n_communities": int(mem.max() + 1), "modularity": q,
                     "seconds": round(time.time() - t0, 1), "graph": f"sample ({sample.vcount()} nodes)"})
        pd.DataFrame(rows).to_csv(RES / "sweep_steps.csv", index=False)          # progress is kept on disk
        print(f"  steps={t} | communities={mem.max() + 1} | Q={q:.4f} | {time.time() - t0:.0f}s", flush=True)
        gc.collect()
    best = max(rows, key=lambda r: r["modularity"])["steps"]
    steps = FULL_STEPS or min(best, MAX_FULL_STEPS)
    print(f"\nBest walk length on the sample: {best} -> full run with steps={steps}")

    # ---- 2) one Walktrap run on the full graph (membership cached on disk)
    cache = RES / f"membership_steps{steps}_n{g.vcount()}_e{g.ecount()}.npy"
    dendro = None
    if cache.exists():
        membership = np.load(cache)
        print(f"Loaded cached partition: {cache.name}")
    else:
        t0 = time.time()
        print("Running Walktrap on the full graph (this is the slow step)...", flush=True)
        dendro, membership = run_walktrap(g, steps)
        np.save(cache, membership)
        print(f"  done in {(time.time() - t0) / 60:.1f} min", flush=True)
    q = g.modularity(membership.tolist(), weights="weight")
    print(f"Full graph: {membership.max() + 1} communities | Q={q:.4f}")
    with open(RES / "chosen_steps.txt", "w") as f:
        f.write(str(steps))
    if dendro is not None:
        dendrogram_curve(g, dendro, int(membership.max() + 1)).to_csv(RES / "dendrogram_cut.csv", index=False)
        del dendro; gc.collect()

    # ---- 3) characterization
    node_comm, struct = structural_summary(g, edges_df, membership)
    node_comm.to_csv(RES / "node_communities.csv", index=False)               # saved early
    prof = content_profile(node_comm, reviews)
    dist = distinctive_games(node_comm, reviews)
    summary = struct.join(prof).join(dist)
    summary.to_csv(RES / "communities_summary.csv")

    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print("\nTop 10 communities:")
    print(summary.head(10)[["n_users", "internal_ratio", "mean_hours", "recommend_rate",
                            "top_games", "distinctive_games"]])
