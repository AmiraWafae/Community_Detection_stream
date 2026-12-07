
import pandas as pd
import networkx as nx
import time
import math

# ==============================
# PARAMETRES
# ==============================

FICHIER_CSV = "user_network_edges.csv"

# Commencer avec une seule execution
NB_EXECUTIONS = 5

# ==============================
# 1. LECTURE DU FICHIER CSV
# ==============================

print("Lecture du fichier CSV...")

df = pd.read_csv(FICHIER_CSV, encoding="utf-8-sig")

# Nettoyage des donnees
df = df.dropna(subset=["source", "target", "weight"])

df["source"] = df["source"].astype(str).str.strip()
df["target"] = df["target"].astype(str).str.strip()

df["weight"] = pd.to_numeric(
    df["weight"],
    errors="coerce"
)

df = df.dropna(subset=["weight"])

# Garder les poids positifs
df = df[df["weight"] > 0]

# Supprimer les noms vides
df = df[
    (df["source"] != "") &
    (df["target"] != "")
]

print("Nombre de relations valides :", len(df))

# ==============================
# 2. CREATION DU GRAPHE
# ==============================

print("\nCreation du graphe...")

G = nx.Graph()

for ligne in df.itertuples(index=False):

    source = ligne.source
    target = ligne.target
    poids = ligne.weight

    if G.has_edge(source, target):
        G[source][target]["weight"] += poids
    else:
        G.add_edge(
            source,
            target,
            weight=poids
        )

print("Nombre d'utilisateurs :", G.number_of_nodes())
print("Nombre de relations :", G.number_of_edges())

# ==============================
# 3. VERIFICATION DES COMPOSANTES CONNEXES
# ==============================

print("\nVERIFICATION DES COMPOSANTES CONNEXES")

composantes = list(nx.connected_components(G))

tailles_composantes = sorted(
    [len(c) for c in composantes],
    reverse=True
)

print("Nombre de composantes connexes :", len(composantes))

print("\nTailles des 10 plus grandes composantes :")

for i, taille in enumerate(tailles_composantes[:10], start=1):
    print("Composante", i, ":", taille, "utilisateurs")

# Enregistrer les tailles des composantes
df_composantes = pd.DataFrame({
    "composante": range(1, len(tailles_composantes) + 1),
    "nombre_utilisateurs": tailles_composantes
})

df_composantes.to_csv(
    "tailles_composantes.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==============================
# 4. APPLICATION DE LPA
# ==============================

print("\nAPPLICATION DE LPA...")

meilleures_communautes = None
meilleure_modularite = -math.inf

debut_total = time.perf_counter()

for i in range(NB_EXECUTIONS):

    debut = time.perf_counter()

    print(
        "\nExecution",
        i + 1,
        "/",
        NB_EXECUTIONS,
        "- LPA en cours...",
        flush=True
    )

    communautes = list(
        nx.community.asyn_lpa_communities(
            G,
            weight="weight",
            seed=i
        )
    )

    modularite = nx.community.modularity(
        G,
        communautes,
        weight="weight"
    )

    duree = time.perf_counter() - debut

    print("Nombre de communautes :", len(communautes))
    print("Modularite :", round(modularite, 4))
    print("Temps :", round(duree, 2), "secondes")

    if modularite > meilleure_modularite:

        meilleure_modularite = modularite
        meilleures_communautes = communautes

duree_total = time.perf_counter() - debut_total

print("\nCalcul LPA termine.")
print("Temps total :", round(duree_total, 2), "secondes")

# ==============================
# 5. VERIFICATION DES UTILISATEURS CLASSES
# ==============================

print("\nVERIFICATION DES UTILISATEURS")

total_affectations = sum(
    len(c) for c in meilleures_communautes
)

utilisateurs_classes = set().union(
    *meilleures_communautes
)

nb_utilisateurs_classes = len(utilisateurs_classes)

print("Utilisateurs dans le graphe :", G.number_of_nodes())
print("Utilisateurs classes :", nb_utilisateurs_classes)

if (
    total_affectations == G.number_of_nodes()
    and utilisateurs_classes == set(G.nodes())
):
    print("Verification reussie : tous les utilisateurs sont classes une seule fois.")
else:
    print("Attention : probleme dans la repartition des utilisateurs.")

# ==============================
# 6. VERIFICATION DE LA GRANULARITE
# ==============================

print("\nDISTRIBUTION DES COMMUNAUTES")

tailles = sorted(
    [len(c) for c in meilleures_communautes],
    reverse=True
)

print("Nombre total de communautes :", len(tailles))
print("Taille minimale :", min(tailles))
print("Taille maximale :", max(tailles))
print("Taille moyenne :", round(sum(tailles) / len(tailles), 2))

print("\nRepartition des communautes :")

print(
    "De 1 a 5 utilisateurs :",
    sum(1 for x in tailles if 1 <= x <= 5)
)

print(
    "De 6 a 20 utilisateurs :",
    sum(1 for x in tailles if 6 <= x <= 20)
)

print(
    "De 21 a 100 utilisateurs :",
    sum(1 for x in tailles if 21 <= x <= 100)
)

print(
    "Plus de 100 utilisateurs :",
    sum(1 for x in tailles if x > 100)
)

# ==============================
# 7. RESULTATS FINAUX
# ==============================

print("\nRESULTATS FINAUX")

print("Nombre de communautes :", len(meilleures_communautes))
print("Modularite :", round(meilleure_modularite, 4))

# Associer chaque utilisateur a sa communaute
utilisateur_communaute = {}

for numero, communaute in enumerate(
    meilleures_communautes,
    start=1
):
    for utilisateur in communaute:
        utilisateur_communaute[utilisateur] = numero

# Tailles des communautes
tailles_resultats = []

for numero, communaute in enumerate(
    meilleures_communautes,
    start=1
):
    tailles_resultats.append({
        "communaute": numero,
        "nombre_utilisateurs": len(communaute)
    })

tailles_resultats = sorted(
    tailles_resultats,
    key=lambda x: x["nombre_utilisateurs"],
    reverse=True
)

print("\nLes 20 plus grandes communautes :")

for ligne in tailles_resultats[:20]:

    print(
        "Communaute",
        ligne["communaute"],
        ":",
        ligne["nombre_utilisateurs"],
        "utilisateurs"
    )

# ==============================
# 8. ENREGISTREMENT DES RESULTATS
# ==============================

print("\nENREGISTREMENT DES RESULTATS...")

resultats = pd.DataFrame({
    "utilisateur": list(utilisateur_communaute.keys()),
    "communaute": list(utilisateur_communaute.values())
})

resultats.to_csv(
    "resultats_lpa.csv",
    index=False,
    encoding="utf-8-sig"
)

df_tailles = pd.DataFrame(tailles_resultats)

df_tailles.to_csv(
    "tailles_communautes.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Fichier cree : resultats_lpa.csv")
print("Fichier cree : tailles_communautes.csv")
print("Fichier cree : tailles_composantes.csv")

# ==============================
# 9. VISUALISATION
# ==============================

if G.number_of_nodes() <= 1500:

    import matplotlib.pyplot as plt

    print("\nCreation du graphe...")

    couleurs = [
        utilisateur_communaute[n]
        for n in G.nodes()
    ]

    positions = nx.spring_layout(
        G,
        weight="weight",
        seed=42,
        iterations=30
    )

    nx.draw(
        G,
        positions,
        node_color=couleurs,
        node_size=20,
        with_labels=False,
        width=0.2
    )

    plt.title("Communautes detectees par LPA")

    plt.savefig(
        "graphe_lpa.png",
        dpi=300
    )

    plt.show()

    print("Graphe cree : graphe_lpa.png")

else:

    print("\nVisualisation du graphe complet ignoree.")
    print("Le reseau contient trop d'utilisateurs pour cette visualisation.")

print("\nPROGRAMME TERMINE.")
