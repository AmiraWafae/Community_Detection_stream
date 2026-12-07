import numpy as np
import pandas as pd
import igraph as ig
import networkx as nx
import matplotlib.pyplot as plt

SRC = "/home/leticia/Documents/Uni/M2/DataMining/user_network_edges.csv"
STEPS = 4            # walk length for Walktrap
TOP_COMMS = 40       # communities drawn in the plot

# 1) Load the edges and give every user an integer id
edges = pd.read_csv(SRC, encoding="utf-8-sig",keep_default_na=False, na_values=[""])
edges = edges.dropna(subset=["source", "target"])
codes, names = pd.factorize(pd.concat([edges["source"], edges["target"]]))
n = len(edges)

g = ig.Graph(n=len(names), edges=list(zip(codes[:n], codes[n:])), directed=False)
g.es["weight"] = edges["weight"].tolist()
g.vs["name"] = list(names)
print("nodes:", g.vcount(), "edges:", g.ecount())

# 2) Walktrap, cut at the maximum modularity
dendro = g.community_walktrap(weights="weight", steps=STEPS)
clusters = dendro.as_clustering()
print("communities:", len(clusters), "| modularity:", round(clusters.modularity, 4))

# 3) Save the membership of every user
pd.DataFrame({"username": g.vs["name"], "community": clusters.membership}) \
  .to_csv("walktrap_communities.csv", index=False)

# 4) Plot: community sizes, and the graph of the largest communities
sizes = np.array(clusters.sizes())
top = np.argsort(sizes)[::-1][:TOP_COMMS]

cg = clusters.cluster_graph()
nxg = nx.Graph(cg.get_edgelist()).subgraph(top.tolist())
pos = nx.spring_layout(nxg, seed=1)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].bar(range(len(top)), sizes[top])
ax[0].set_yscale("log")
ax[0].set_title("Size of the largest communities")
nx.draw(nxg, pos, ax=ax[1], width=0.3, alpha=0.8,
        node_size=[20 + 3 * np.sqrt(sizes[v]) for v in nxg.nodes])
ax[1].set_title("Graph of communities (node size = members)")
fig.tight_layout()
fig.savefig("walktrap_result.png", dpi=150)
plt.show()
