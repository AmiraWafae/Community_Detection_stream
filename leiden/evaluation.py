"""
evaluation.py - Évaluation de la partition Leiden (à lancer APRÈS script.py)

1) Qualité globale     : modularité Q, nombre de communautés
2) Stabilité de Leiden : NMI (Normalized Mutual Information) / ARI (Adjusted Rand Index) entre plusieurs graines (seeds)
3) Structure           : couverture et conductance moyenne
4) Contenu             : similarité de Jaccard des jeux joués (intra vs inter-communautés)
                         et NMI / ARI vs pseudo-vérités terrain (jeu préféré, tag dominant)

La partition évaluée est celle écrite par script.py (results/node_communities.csv).
Sorties : results/evaluation_resume.csv  +  results/figures/E1_*.png, E2_*.png
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import igraph as ig
import leidenalg as la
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
DATA = str(DATA_DIR / "reduced_ds.csv")
EDGES_FILE = str(DATA_DIR / "user_network_edges.csv")
OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)
FIG = OUT / "figures"; FIG.mkdir(parents=True, exist_ok=True)

SEEDS = [1, 2, 3]          # graines pour le test de stabilité (5 si vous avez le temps)
N_ITER = 10                # itérations de Leiden pour le test de stabilité
GAMMA = 1.0
N_PAIRS = 200_000
GENERIC_TAGS = {"Singleplayer", "Multiplayer", "Action", "Co-op", "Adventure", "Online Co-Op",
                "Open World", "First-Person", "Third Person", "3D", "Atmospheric", "Great Soundtrack",
                "Story Rich", "Controller", "Cinematic", "Fantasy", "Realistic", "PvE", "PvP",
                "Local Co-Op", "2D", "Difficult", "Funny", "Exploration", "Female Protagonist"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
rng = np.random.default_rng(0)


def nmi(a, b):
    return ig.compare_communities(a, b, method="nmi")


def ari(a, b):
    return ig.compare_communities(a, b, method="adjusted_rand")


# ------------------------------------------------------------- données
def load_reviews(path):
    df = pd.read_csv(path).dropna(subset=["username"]).copy()
    df["username"] = df["username"].astype(str).str.strip()
    df = df[df["username"] != ""]
    return (df.sort_values("hours_played", ascending=False)
              .drop_duplicates(["username", "game_key"]))


def load_graph():
    if not Path(EDGES_FILE).exists():
        raise SystemExit("user_network_edges.csv introuvable : lancez d'abord script.py")
    df = pd.read_csv(EDGES_FILE).dropna(subset=["source", "target", "weight"]).copy()
    df["source"] = df["source"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()
    df = df[(df["source"] != "") & (df["target"] != "") & (df["source"] != df["target"])]
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
    df = df.dropna(subset=["weight"]).groupby(["source", "target"], as_index=False)["weight"].mean()

    nodes = pd.Index(pd.concat([df["source"], df["target"]]).unique())
    idx = {n: i for i, n in enumerate(nodes)}
    g = ig.Graph(n=len(nodes), directed=False)
    g.vs["name"] = nodes.tolist()
    g.add_edges([(idx[u], idx[v]) for u, v in zip(df["source"], df["target"])])
    g.es["weight"] = df["weight"].tolist()
    return df, g


def load_reference_partition(g):
    """Partition produite par script.py ; à défaut, une exécution Leiden (seed=42)."""
    f = OUT / "node_communities.csv"
    if f.exists():
        nc = pd.read_csv(f)
        mp = dict(zip(nc["user"].astype(str).str.strip(), nc["community"]))
        mem = [mp.get(n) for n in g.vs["name"]]
        if None not in mem:
            print(f"Partition lue depuis {f.name}")
            return mem
    print("node_communities.csv absent/incomplet : calcul d'une partition Leiden (seed=42)")
    return la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight",
                             resolution_parameter=GAMMA, seed=42).membership


# ------------------------------------------------- 2) stabilité des graines
def stability(g):
    print("\n[2] Stabilité de Leiden (γ=%.1f, n_iterations=%d)" % (GAMMA, N_ITER))
    parts = []
    for sd in SEEDS:
        p = la.find_partition(g, la.RBConfigurationVertexPartition, weights="weight",
                              resolution_parameter=GAMMA, n_iterations=N_ITER, seed=sd)
        parts.append(p.membership)
        print(f"  seed={sd} | communautés={len(p)} | Q={g.modularity(p.membership, weights='weight'):.4f}")
    k = len(parts)
    M_nmi = np.eye(k); M_ari = np.eye(k)
    for i in range(k):
        for j in range(i + 1, k):
            M_nmi[i, j] = M_nmi[j, i] = nmi(parts[i], parts[j])
            M_ari[i, j] = M_ari[j, i] = ari(parts[i], parts[j])
    off = ~np.eye(k, dtype=bool)
    print(f"  NMI moyen entre graines = {M_nmi[off].mean():.3f} | ARI moyen = {M_ari[off].mean():.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, M, t in zip(axes, [M_nmi, M_ari], ["NMI", "ARI"]):
        im = ax.imshow(M, vmin=0.5, vmax=1, cmap="Blues")
        ax.set_xticks(range(k)); ax.set_yticks(range(k))
        ax.set_xticklabels([f"s{s}" for s in SEEDS]); ax.set_yticklabels([f"s{s}" for s in SEEDS])
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8)
        ax.set_title(f"Stabilité ({t}) entre graines"); fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(FIG / "E1_stabilite_graines.png", bbox_inches="tight"); plt.close(fig)
    return {"stabilite_NMI_moyen": float(M_nmi[off].mean()), "stabilite_ARI_moyen": float(M_ari[off].mean())}


# ------------------------------------------- 3) métriques structurelles
def structural(g, edges_df, membership):
    print("\n[3] Métriques structurelles")
    mem = np.array(membership)
    idx = {n: i for i, n in enumerate(g.vs["name"])}
    u = edges_df.source.map(idx).values; v = edges_df.target.map(idx).values; w = edges_df.weight.values
    cu, cv = mem[u], mem[v]
    internal = cu == cv
    coverage = w[internal].sum() / w.sum()
    ncom = mem.max() + 1
    vol = np.bincount(cu, weights=w, minlength=ncom) + np.bincount(cv, weights=w, minlength=ncom)
    cut = np.bincount(cu[~internal], weights=w[~internal], minlength=ncom) + \
        np.bincount(cv[~internal], weights=w[~internal], minlength=ncom)
    size = np.bincount(mem, minlength=ncom)
    with np.errstate(divide="ignore", invalid="ignore"):
        cond = cut / vol
    big = size >= 50
    print(f"  Couverture (poids interne / total) = {coverage:.3f}")
    print(f"  Conductance moyenne (communautés ≥50 users) = {np.nanmean(cond[big]):.3f}  (plus bas = mieux)")
    return {"couverture": float(coverage), "conductance_moyenne_(>=50_users)": float(np.nanmean(cond[big]))}


# ------------------------------------------ 4) évaluation par le contenu
def content_eval(g, membership, reviews):
    print("\n[4] Évaluation par le contenu (jeux joués)")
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
        return inter / (deg[i] + deg[j] - inter)

    # paires intra : communauté tirée au hasard (pondérée par la taille), puis 2 membres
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
    # paires inter : utilisateurs aléatoires de communautés différentes
    x = rng.integers(0, len(names), N_PAIRS * 2); y = rng.integers(0, len(names), N_PAIRS * 2)
    m = mem[x] != mem[y]
    j_inter = jaccard(x[m][:N_PAIRS], y[m][:N_PAIRS])
    print(f"  Jaccard moyen intra = {j_intra.mean():.3f} | inter = {j_inter.mean():.3f} "
          f"| ratio = {j_intra.mean() / j_inter.mean():.1f}x")

    # pseudo-vérités terrain
    fav = rv.sort_values("hours_played", ascending=False).drop_duplicates("username").set_index("username")["game_key"]
    lab_fav = pd.Series(names).map(fav)
    tags = rv.drop_duplicates("game_key").set_index("game_key")["genre"].apply(
        lambda x: [t for t in ast.literal_eval(x) if t not in GENERIC_TAGS] if isinstance(x, str) else [])
    all_tags = sorted({t for l in tags for t in l})
    tix = {t: i for i, t in enumerate(all_tags)}
    G = np.zeros((len(gcat.categories), len(all_tags)))
    for gi, key in enumerate(gcat.categories):
        for t in tags.get(key, []):
            G[gi, tix[t]] = 1
    U = (B @ sp.csr_matrix(G)).toarray()
    lab_tag = pd.Series(np.array(all_tags)[U.argmax(axis=1)])
    res = {}
    for nm, lab in [("jeu_prefere", lab_fav), ("tag_dominant", lab_tag)]:
        codes = pd.factorize(lab.fillna("NA"))[0].tolist()
        res[f"NMI_{nm}"] = nmi(membership, codes); res[f"ARI_{nm}"] = ari(membership, codes)
        res[f"NMI_{nm}_aleatoire"] = nmi(rng.permutation(membership).tolist(), codes)   # référence
        print(f"  {nm}: NMI={res[f'NMI_{nm}']:.3f} (aléatoire {res[f'NMI_{nm}_aleatoire']:.3f}) | "
              f"ARI={res[f'ARI_{nm}']:.3f}")
    res.update({"jaccard_intra": float(j_intra.mean()), "jaccard_inter": float(j_inter.mean()),
                "ratio_intra_inter": float(j_intra.mean() / j_inter.mean())})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(j_inter, bins=40, alpha=0.6, label=f"inter (moy={j_inter.mean():.2f})", density=True)
    axes[0].hist(j_intra, bins=40, alpha=0.6, label=f"intra (moy={j_intra.mean():.2f})", density=True)
    axes[0].set_xlabel("Similarité de Jaccard des jeux joués"); axes[0].legend()
    axes[0].set_title("Intra vs inter-communautés")
    axes[1].bar(["jeu préféré", "jeu préféré\n(aléatoire)", "tag dominant", "tag dominant\n(aléatoire)"],
                [res["NMI_jeu_prefere"], res["NMI_jeu_prefere_aleatoire"],
                 res["NMI_tag_dominant"], res["NMI_tag_dominant_aleatoire"]],
                color=["#4c72b0", "#c0c0c0", "#55a868", "#c0c0c0"])
    axes[1].set_ylabel("NMI"); axes[1].set_title("Accord avec pseudo-vérités terrain")
    fig.tight_layout(); fig.savefig(FIG / "E2_evaluation_contenu.png", bbox_inches="tight"); plt.close(fig)
    return res


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    reviews = load_reviews(DATA)
    edges_df, g = load_graph()
    print(f"Graphe : {g.vcount()} noeuds, {g.ecount()} arêtes")

    ref = load_reference_partition(g)
    q = g.modularity(ref, weights="weight")
    print(f"\n[1] Partition évaluée : {len(set(ref))} communautés | Q = {q:.4f}")

    summary = {"n_communautes": len(set(ref)), "modularite_Q": float(q)}
    summary.update(stability(g))
    summary.update(structural(g, edges_df, ref))
    summary.update(content_eval(g, ref, reviews))

    pd.DataFrame([summary]).to_csv(OUT / "evaluation_resume.csv", index=False)
    print("\nFichier écrit :", OUT / "evaluation_resume.csv")
