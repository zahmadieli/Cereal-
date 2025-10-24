
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
from pathlib import Path


CSV_PATH = "/Users/zainabahmadi/Desktop/INST447/module3/cereal.csv"   
df = pd.read_csv(CSV_PATH)


name_col = next((c for c in df.columns if c.lower() in ("name","cereal","cereal_name")), df.columns[0])
df.columns = [c.strip().lower().replace(" ", "_").replace("-", "_") for c in df.columns]
name_col = name_col.lower()


numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
features = [c for c in numeric_cols if c not in ("shelf","rating","weight","cups")]
df = df.dropna(subset=[name_col]).copy()
for c in features:
    if df[c].isna().any():
        df[c] = df[c].fillna(df[c].median())


X = df[features].values
Xz = StandardScaler().fit_transform(X)


S = cosine_similarity(Xz)

names = df[name_col].astype(str).reset_index(drop=True)
index = {n.lower(): i for i, n in enumerate(names)}

def top_k_similar(query_name: str, k: int = 10):
    q = query_name.lower()
    if q not in index:
        
        candidates = [n for n in index if q in n or n in q]
        if not candidates:
            raise ValueError(f"'{query_name}' not found in dataset.")
        qidx = index[candidates[0]]
    else:
        qidx = index[q]
    sims = S[qidx].copy()
    sims[qidx] = -np.inf
    top_idx = np.argsort(sims)[::-1][:k]
    return pd.DataFrame({
        "rank": range(1, k+1),
        "cereal": names.iloc[top_idx].values,
        "similarity": sims[top_idx].round(3)
    })


queries = ["Cheerios", "Corn Flakes", "Cocoa Puffs"]  
all_rows = []
out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)

for q in queries:
    table = top_k_similar(q, k=10)
    table.insert(0, "query", q)
    all_rows.append(table)


combined = pd.concat(all_rows, ignore_index=True)
combined.to_csv(out_dir / "cereal_similarity_top10.csv", index=False)
print("Saved:", out_dir / "cereal_similarity_top10.csv")
print(combined.to_string(index=False))


def save_bar_chart(table: pd.DataFrame, query: str):
    plt.figure(figsize=(8,4))
    plt.bar(table["cereal"], table["similarity"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("similarity")
    plt.title(f"Top-10 Cereals Most Similar to {query}")
    plt.tight_layout()
    fname = out_dir / f"top10_{query.lower().replace(' ','_')}.png"
    plt.savefig(fname, dpi=180)
    plt.show()
    print("Saved chart:", fname)

for q in queries:
    t = combined[combined["query"] == q][["rank","cereal","similarity"]]
    save_bar_chart(t, q)


from sklearn.decomposition import PCA
q = queries[0]  
qidx = index[q.lower()]
sims = S[qidx].copy(); sims[qidx] = -np.inf
nn_idx = np.argsort(sims)[::-1][:10]

X2 = PCA(n_components=2, random_state=42).fit_transform(Xz)
plt.figure(figsize=(7,5))
plt.scatter(X2[:,0], X2[:,1], alpha=0.35, label="All cereals")
plt.scatter(X2[qidx,0], X2[qidx,1], s=140, marker='*', label=f"Query: {q}")
mask = names.index.isin(nn_idx)
plt.scatter(X2[mask,0], X2[mask,1], s=70, label="Top-10 neighbors")
plt.xlabel("PC1"); plt.ylabel("PC2"); plt.title(f"Cereals PCA — '{q}' and its neighbors")
plt.legend(); plt.tight_layout()
pca_path = out_dir / f"pca_{q.lower().replace(' ','_')}.png"
plt.savefig(pca_path, dpi=180)
plt.show()
print("Saved PCA:", pca_path)
