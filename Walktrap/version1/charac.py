import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ATTR = "/home/leticia/Documents/Uni/M2/DataMining/reduced_ds.csv"        # output of the column-cleaning script
MEMB = "/home/leticia/Documents/Uni/M2/DataMining/walktrap/walktrap_communities.csv"    # output of the Walktrap step
MIN_SIZE = 30                        # ignore communities smaller than this in the report
POSITIVE_VALUE = "Recommended"       # adjust to your data
GENRE_SEP = ","                     # e.g. "," if a cell holds several genres

# ---- 1) load, keeping names like "null" / "NaN" as real usernames ----
cols = ["username", "game_name", "hours_played", "recommendation", "helpful",
        "funny", "review_len", "genre", "developer", "publisher"]
attrs = pd.read_csv(ATTR, encoding="utf-8-sig", usecols=cols,
                    keep_default_na=False, na_values=[""],
                    dtype={"genre": "category", "developer": "category",
                           "publisher": "category", "recommendation": "category"})
attrs["hours_played"] = pd.to_numeric(attrs["hours_played"].astype(str).str.replace(",", ""), errors="coerce")
memb = pd.read_csv(MEMB, keep_default_na=False, na_values=[""])

df = attrs.merge(memb, on="username", how="inner")
print(f"users in graph: {len(memb)} | users with attributes: {df['username'].nunique()}")

# ---- 2) user-level table, then community-level statistics ----
users = (df.groupby("username")
           .agg(community=("community", "first"),
                n_games=("game_name", "nunique"),
                total_hours=("hours_played", "sum"),
                helpful=("helpful", "sum"),
                review_len=("review_len", "mean"))
           .reset_index())

df["is_positive"] = (df["recommendation"].astype(str) == POSITIVE_VALUE)

summary = (users.groupby("community")
             .agg(n_users=("username", "size"),
                  median_games=("n_games", "median"),
                  median_hours=("total_hours", "median"),
                  mean_helpful=("helpful", "mean"),
                  mean_review_len=("review_len", "mean"))
             .join(df.groupby("community")["is_positive"].mean().rename("pct_recommended")))
summary = summary[summary["n_users"] >= MIN_SIZE].sort_values("n_users", ascending=False)

# ---- 3) what characterizes each community: over-represented items (lift) ----
def top_features(col, k=3, min_count=5):
    d = df[["community", col]].dropna()
    if GENRE_SEP and col == "genre":
        d = d.assign(genre=d["genre"].astype(str).str.split(GENRE_SEP)).explode("genre")
        d["genre"] = d["genre"].str.strip()
    d[col] = d[col].astype(str)
    glob = d[col].value_counts(normalize=True)                # share in the whole dataset
    cnt = d.groupby(["community", col]).size().rename("n").reset_index()
    cnt["share"] = cnt["n"] / cnt.groupby("community")["n"].transform("sum")
    cnt["lift"] = cnt["share"] / cnt[col].map(glob)           # >1 = over-represented
    cnt = cnt[(cnt["n"] >= min_count) & cnt["community"].isin(summary.index)]
    cnt = cnt.sort_values(["community", "lift"], ascending=[True, False]).groupby("community").head(k)
    return cnt.groupby("community")[col].apply(lambda s: " | ".join(s))

for col in ["game_name", "genre", "developer"]:
    summary[f"top_{col}"] = top_features(col)

# most played games by raw popularity (complements the lift view)
summary["most_played"] = (df[df["community"].isin(summary.index)]
                          .groupby(["community", "game_name"]).size().rename("n").reset_index()
                          .sort_values(["community", "n"], ascending=[True, False])
                          .groupby("community").head(3)
                          .groupby("community")["game_name"].apply(lambda s: " | ".join(s)))

summary.to_csv("community_summary.csv")
print(summary.head(15).to_string())

# global averages, to compare communities against
print("\nGlobal: median games", users["n_games"].median(),
      "| median hours", users["total_hours"].median(),
      "| % recommended", round(df["is_positive"].mean(), 3))

# ---- 4) quick comparison chart for the 15 largest communities ----
top = summary.head(15)
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, col, title in zip(ax, ["n_users", "median_hours", "pct_recommended"],
                         ["Users", "Median total hours", "% recommended"]):
    a.bar(top.index.astype(str), top[col])
    a.set_title(title); a.set_xlabel("community")
fig.tight_layout()
fig.savefig("community_stats.png", dpi=150)
plt.show()
