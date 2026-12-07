"""
wt_evaluation.py - Evaluation of the Walktrap partition (run AFTER wt_script.py)

1) Global quality : modularity Q, number of communities
2) Stability      : Walktrap is deterministic, so seeds are useless. Instead a connected SAMPLE of the
                    graph is perturbed (a random fraction of the edges is removed), Walktrap is rerun and
                    the partitions are compared with NMI / ARI.
3) Structure      : coverage and mean conductance
4) Content        : Jaccard similarity of the games played (intra vs inter-community) and NMI / ARI
                    against pseudo ground truths (favourite game, dominant tag)
5) Optional       : NMI / ARI against the Leiden partition (results/node_communities.csv) if it exists

Outputs: results_walktrap/evaluation_summary.csv + figures/E1_*.png, E2_*.png
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import igraph as ig
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wt_common import RES, FIG, HERE, CSV_KW, load_reviews, load_graph, parse_list, bfs_subgraph, run_walktrap

STAB_NODES = 15000     # the stability test runs on a connected sample of this size (cheap)
N_PERTURB = 3          # number of perturbed graphs for the stability test (each one reruns Walktrap)
DROP_FRAC = 0.10       # fraction of edges removed in each perturbed graph
N_PAIRS = 100_000
LEIDEN_FILE = HERE / "results" / "node_communities.csv"
GENERIC_TAGS = {"Singleplayer", "Multiplayer", "Action", "Co-op", "Adventure", "Online Co-Op",
                "Open World", "First-Person", "Third Person", "3D", "Atmospheric", "Great Soundtrack",
                "Story Rich", "Controller", "Cinematic", "Fantasy", "Realistic", "PvE", "PvP",
                "Local Co-Op", "2D", "Difficult", "Funny", "Exploration", "Female Protagonist"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(0)


def nmi(a, b):
    return ig.compare_communities(list(a), list(b), method="nmi")


def ari(a, b):
    return ig.compare_communities(list(a), list(b), method="adjusted_rand")


def load_partition(f, names):
    nc = pd.read_csv(f, **CSV_KW)
    mp = dict(zip(nc["user"].astype(str).str.strip(), nc["community"]))
    mem = [mp.get(n) for n in names]
    return None if any(m is None for m in mem) else [int(m) for m in mem]


# ------------------------------------------------------------ 2) stability
def stability(g, steps):
    sub = bfs_subgraph(g, STAB_NODES)
    print(f"\n[2] Stability on a sample of {sub.vcount()} nodes (walk length={steps}, "
          f"{N_PERTURB} graphs with {DROP_FRAC:.0%} of edges removed)")
    ref = run_walktrap(sub, steps)[1]
    parts, labels = [ref], ["reference\n(sample)"]
    for r in range(N_PERTURB):
        keep = np.flatnonzero(np.random.default_rng(r).random(sub.ecount()) >= DROP_FRAC).tolist()
        pert = sub.subgraph_edges(keep, delete_vertices=False)
        p = run_walktrap(pert, steps)[1]
        parts.append(p); labels.append(f"perturbed {r + 1}")
        print(f"  perturbed {r + 1}: communities={len(set(p))} | NMI vs reference={nmi(ref, p):.3f}")
    k = len(parts)
    M_nmi, M_ari = np.eye(k), np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            M_nmi[i, j] = M_nmi[j, i] = nmi(parts[i], parts[j])
            M_ari[i, j] = M_ari[j, i] = ari(parts[i], parts[j])
    off = ~np.eye(k, dtype=bool)
    print(f"  mean NMI = {M_nmi[off].mean():.3f} | mean ARI = {M_ari[off].mean():.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, M, t in zip(axes, [M_nmi, M_ari], ["NMI", "ARI"]):
        im = ax.imshow(M, vmin=0.5, vmax=1, cmap="Blues")
        ax.set_xticks(range(k)); ax.set_yticks(range(k))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8); ax.set_yticklabels(labels, fontsize=8)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"Stability ({t}) under edge removal"); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "E1_stability.png", bbox_inches="tight"); plt.close(fig)
    return {"stability_NMI_mean": float(M_nmi[off].mean()), "stability_ARI_mean": float(M_ari[off].mean())}


# ------------------------------------------------------ 3) structure
def structural(g, edges_df, membership):
    print("\n[3] Structural metrics")
    mem = np.array(membership)
    idx = {n: i for i, n in enumerate(g.vs["name"])}
    u = edges_df.source.map(idx).values; v = edges_df.target.map(idx).values; w = edges_df.weight.values
    cu, cv = mem[u], mem[v]
    internal = cu == cv
    coverage = w[internal].sum() / w.sum()
    ncom = mem.max() + 1
    vol = np.bincount(cu, weights=w, minlength=ncom) + np.bincount(cv, weights=w, minlength=ncom)
    cut = (np.bincount(cu[~internal], weights=w[~internal], minlength=ncom) +
           np.bincount(cv[~internal], weights=w[~internal], minlength=ncom))
    size = np.bincount(mem, minlength=ncom)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = cut / vol
    big = size >= 50
    cond_big = float(np.nanmean(cond[big])) if big.any() else float("nan")
    print(f"  Coverage (internal weight / total) = {coverage:.3f}")
    print(f"  Mean conductance (communities >= 50 users) = {cond_big:.3f}  (lower = better)")
    return {"coverage": float(coverage), "mean_conductance_(>=50_users)": cond_big}


# ------------------------------------------------------ 4) content
def content_eval(g, membership, reviews):
    print("\n[4] Content evaluation (games played)")
    names = g.vs["name"]; mem = np.array(membership)
    rv = reviews[reviews.username.isin(set(names))]
    uidx = {n: i for i, n in enumerate(names)}
    gcat = pd.Categorical(rv.game_key)
    B = sp.csr_matrix((np.ones(len(rv)), (rv.username.map(uidx).values, gcat.codes)),
                      shape=(len(names), len(gcat.categories)))
    B.data[:] = 1
    deg = np.asarray(B.sum(axis=1)).ravel()

    def jaccard(i, j):
        inter = np.asarray(B[i].multiply(B[j]).sum(axis=1)).ravel()
        union = deg[i] + deg[j] - inter
        return np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)

    order = np.argsort(mem); sorted_m = mem[order]
    starts = np.searchsorted(sorted_m, np.arange(mem.max() + 2))
    sizes = np.diff(starts)
    ok = np.where(sizes >= 2)[0]
    cs = rng.choice(ok, size=N_PAIRS, p=sizes[ok] / sizes[ok].sum())
    off1 = (rng.random(N_PAIRS) * sizes[cs]).astype(int)
    off2 = (rng.random(N_PAIRS) * sizes[cs]).astype(int)
    keep = off1 != off2
    a = order[starts[cs][keep] + off1[keep]]; b = order[starts[cs][keep] + off2[keep]]
    j_intra = jaccard(a, b)
    x = rng.integers(0, len(names), N_PAIRS * 2); y = rng.integers(0, len(names), N_PAIRS * 2)
    m = mem[x] != mem[y]
    j_inter = jaccard(x[m][:N_PAIRS], y[m][:N_PAIRS])
    print(f"  Mean Jaccard intra = {j_intra.mean():.3f} | inter = {j_inter.mean():.3f} "
          f"| ratio = {j_intra.mean() / max(j_inter.mean(), 1e-9):.1f}x")

    # pseudo ground truths
    fav = rv.sort_values("hours_played", ascending=False).drop_duplicates("username").set_index("username")["game_key"]
    lab_fav = pd.Series(names).map(fav)
    tags = rv.drop_duplicates("game_key").set_index("game_key")["genre"].map(
        lambda x: [t for t in parse_list(x) if t not in GENERIC_TAGS])
    all_tags = sorted({t for l in tags for t in l})
    tix = {t: i for i, t in enumerate(all_tags)}
    G = np.zeros((len(gcat.categories), len(all_tags)))
    for gi, key in enumerate(gcat.categories):
        for t in tags.get(key, []):
            G[gi, tix[t]] = 1
    if all_tags:
        U = (B @ sp.csr_matrix(G)).tocsr()                 # sparse: users x tags
        has_tag = np.asarray(U.max(axis=1).todense()).ravel() > 0
        top_tag = np.asarray(U.argmax(axis=1)).ravel()
        lab_tag = pd.Series(np.where(has_tag, np.array(all_tags + [""])[top_tag], None))
    else:                                                  # no usable genre column
        lab_tag = pd.Series([None] * len(names))
    res = {}
    for nm, lab in [("favourite_game", lab_fav), ("dominant_tag", lab_tag)]:
        codes = pd.factorize(lab.fillna("NA"))[0].tolist()
        res[f"NMI_{nm}"] = nmi(membership, codes); res[f"ARI_{nm}"] = ari(membership, codes)
        res[f"NMI_{nm}_random"] = nmi(rng.permutation(membership).tolist(), codes)
        print(f"  {nm}: NMI={res[f'NMI_{nm}']:.3f} (random {res[f'NMI_{nm}_random']:.3f}) | ARI={res[f'ARI_{nm}']:.3f}")
    res.update({"jaccard_intra": float(j_intra.mean()), "jaccard_inter": float(j_inter.mean()),
                "ratio_intra_inter": float(j_intra.mean() / max(j_inter.mean(), 1e-9))})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(j_inter, bins=40, alpha=0.6, label=f"inter (mean={j_inter.mean():.2f})", density=True)
    axes[0].hist(j_intra, bins=40, alpha=0.6, label=f"intra (mean={j_intra.mean():.2f})", density=True)
    axes[0].set_xlabel("Jaccard similarity of the games played"); axes[0].legend()
    axes[0].set_title("Intra vs inter-community")
    axes[1].bar(["favourite\ngame", "favourite game\n(random)", "dominant\ntag", "dominant tag\n(random)"],
                [res["NMI_favourite_game"], res["NMI_favourite_game_random"],
                 res["NMI_dominant_tag"], res["NMI_dominant_tag_random"]],
                color=["#4c72b0", "#c0c0c0", "#55a868", "#c0c0c0"])
    axes[1].set_ylabel("NMI"); axes[1].set_title("Agreement with pseudo ground truths")
    fig.tight_layout(); fig.savefig(FIG / "E2_content_evaluation.png", bbox_inches="tight"); plt.close(fig)
    return res


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ref_file = RES / "node_communities.csv"
    if not ref_file.exists():
        raise SystemExit("results_walktrap/node_communities.csv not found: run wt_script.py first")
    steps = int((RES / "chosen_steps.txt").read_text())
    reviews = load_reviews()
    edges_df, g = load_graph()
    print(f"Graph: {g.vcount()} nodes, {g.ecount()} edges")
    ref = load_partition(ref_file, g.vs["name"])
    if ref is None:
        raise SystemExit("node_communities.csv does not match this graph (is MAX_NODES the same as in wt_script.py?)")

    q = g.modularity(ref, weights="weight")
    print(f"\n[1] Evaluated partition: {len(set(ref))} communities | Q = {q:.4f}")
    summary = {"walk_length": steps, "n_communities": len(set(ref)), "modularity_Q": float(q)}
    summary.update(stability(g, steps))
    summary.update(structural(g, edges_df, ref))
    summary.update(content_eval(g, ref, reviews))

    if LEIDEN_FILE.exists():
        lei = load_partition(LEIDEN_FILE, g.vs["name"])
        if lei is not None:
            summary.update({"NMI_vs_Leiden": nmi(ref, lei), "ARI_vs_Leiden": ari(ref, lei),
                            "n_communities_Leiden": len(set(lei))})
            print(f"\n[5] Walktrap vs Leiden: NMI={summary['NMI_vs_Leiden']:.3f} | ARI={summary['ARI_vs_Leiden']:.3f}")

    pd.DataFrame([summary]).to_csv(RES / "evaluation_summary.csv", index=False)
    print("\nFile written:", RES / "evaluation_summary.csv")
