import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

K = 3


def save_plot(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


def show_table(table, name):
    print(table.round(4).to_string())
    table.to_csv(f"results/{name}.csv")


# B1 - Wine dataset

wine = load_wine(as_frame=True)
X = wine.data

print("\nB1 - Wine dataset")
print(wine.DESCR)
print("Shape:", X.shape)
print(X.describe().T.round(2))

stats = pd.DataFrame({
    "Range": X.max() - X.min(),
    "STD": X.std()
})

show_table(stats, "B1_statistics")


# B2 - PCA without scaling

print("\nB2 - Raw PCA")

raw_pca = PCA().fit(X)

print("PC1 variance:", raw_pca.explained_variance_ratio_[0])

raw_loadings = pd.Series(
    raw_pca.components_[0], index=X.columns
)

print(raw_loadings.sort_values(ascending=False))


# B3 - PCA with scaling

print("\nB3 - Scaled PCA")

scaler = StandardScaler()
Z = scaler.fit_transform(X)

print("Means:", Z.mean(axis=0).round(4))
print("Standard deviations:", Z.std(axis=0).round(4))

pca = PCA()
scores = pca.fit_transform(Z)

ratios = pca.explained_variance_ratio_
cumulative = np.cumsum(ratios)
components = np.arange(1, len(ratios) + 1)

table = pd.DataFrame({
    "Component": components,
    "Variance": ratios,
    "Cumulative": cumulative
})

show_table(table, "B3_variance")

print("Components for 90%:", np.searchsorted(cumulative, 0.9) + 1)
print("PC1 + PC2 variance:", cumulative[1])

plt.figure()
plt.bar(components, ratios, label="Individual")
plt.plot(components, cumulative, "o-", label="Cumulative")
plt.axhline(0.9, color="red", linestyle="--")
plt.xlabel("Principal component")
plt.ylabel("Explained variance")
plt.legend()
save_plot("B3_scree")

loadings = pd.DataFrame({
    "PC1": pca.components_[0],
    "PC2": pca.components_[1]
}, index=X.columns)

show_table(loadings, "B3_loadings")

for col in ["PC1", "PC2"]:
    print(f"\n{col} loadings:")
    print(loadings[col].sort_values(ascending=False))

plt.figure()
plt.scatter(scores[:, 0], scores[:, 1], alpha=0.7)
plt.xlabel("PC1")
plt.ylabel("PC2")
save_plot("B3_pca")


# B4 - KMeans and elbow method

print("\nB4 - Random initializations")

rows = []

for seed in range(8):
    model = KMeans(
        n_clusters=3, n_init=1, random_state=seed
    ).fit(Z)

    rows.append({
        "Seed": seed,
        "Inertia": model.inertia_
    })

show_table(pd.DataFrame(rows), "B4_seeds")

rows = []

for k in range(1, 11):
    model = KMeans(
        n_clusters=k, n_init=10, random_state=0
    ).fit(Z)

    rows.append({
        "K": k,
        "Inertia": model.inertia_
    })

elbow = pd.DataFrame(rows)
show_table(elbow, "B4_elbow")

plt.figure()
plt.plot(elbow["K"], elbow["Inertia"], "o-")
plt.xticks(range(1, 11))
plt.xlabel("Number of clusters")
plt.ylabel("Inertia")
save_plot("B4_elbow")


# B5 - Cluster interpretation

print("\nB5 - Cluster interpretation")

km = KMeans(
    n_clusters=K, n_init=10, random_state=0
).fit(Z)

print("Chosen K:", K)
print("Cluster sizes:", np.bincount(km.labels_))

centers = pd.DataFrame(
    scaler.inverse_transform(km.cluster_centers_),
    columns=X.columns
)

show_table(centers.T, "B5_centers")

plt.figure()
plt.scatter(
    scores[:, 0], scores[:, 1],
    c=km.labels_, cmap="viridis"
)
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.colorbar(label="Cluster")
save_plot("B5_clusters")


# B6 - Compare clusters with cultivars

print("\nB6 - Cluster agreement")

cultivar = wine.target
rows = []

for name, data in [
    ("Scaled", Z),
    ("Raw", X),
    ("PCA 2D", scores[:, :2])
]:
    labels = KMeans(
        n_clusters=3, n_init=10, random_state=0
    ).fit_predict(data)

    table = pd.crosstab(cultivar, labels)
    purity = table.max(axis=0).sum() / len(cultivar)

    print("\n", name)
    print(table)
    print("Purity:", purity)

    table.to_csv(f"results/B6_{name.replace(' ', '_')}.csv")

    rows.append({
        "Method": name,
        "Purity": purity
    })

agreement = pd.DataFrame(rows)

print("\nAgreement results:")
print(agreement.round(4).to_string(index=False))

agreement.to_csv("results/B_agreement.csv", index=False)


# Bonus - Supervised classification

print("\nBonus - Wine classification")

Xt, Xv, yt, yv = train_test_split(
    X, cultivar, test_size=0.25,
    random_state=42, stratify=cultivar
)

models = {
    "Scaled KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(5)
    ),
    "PCA KNN": make_pipeline(
        StandardScaler(),
        PCA(n_components=2),
        KNeighborsClassifier(5)
    )
}

for name, model in models.items():
    model.fit(Xt, yt)
    print(name, "Accuracy:", model.score(Xv, yv))

print("\nSession B completed.")