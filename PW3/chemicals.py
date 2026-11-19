import pandas as pd, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("chemicals_cancer.csv")
chems = ["benzene", "cadmium"]

print("== NAIVE correlations with malignancy ==")
for c in chems:
    r, p = stats.pearsonr(df[c], df["malignancy"])
    print(f"{c:8s} r={r:.3f}  p={p:.2e}")
print("\nCorrelation matrix:\n", df.corr().round(3))


print("\n== Within a narrow pollution band (50 +/- w) ==")
for w in [10, 5, 3]:
    s = df[(df.pollution_index > 50 - w) & (df.pollution_index < 50 + w)]
    out = ", ".join(f"{c} r={stats.pearsonr(s[c], s.malignancy)[0]:.3f}" for c in chems)
    print(f"w={w:2d} n={len(s):3d}: {out}")


def resid(y, x):
    A = np.c_[np.ones(len(x)), x]
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]

print("\n== Partial correlation, controlling pollution_index ==")
for c in chems:
    r, p = stats.pearsonr(resid(df[c], df.pollution_index),
                          resid(df.malignancy, df.pollution_index))
    print(f"{c:8s} partial r={r:.3f}  p={p:.3g}")


fig, ax = plt.subplots(2, 3, figsize=(14, 8))
for i, c in enumerate(chems):
    ax[0, i].scatter(df[c], df.malignancy, s=6, alpha=.5)
    ax[0, i].set(xlabel=c, ylabel="malignancy", title=f"All patients: {c}")
ax[0, 2].scatter(df.pollution_index, df.cadmium, s=6, alpha=.5)
ax[0, 2].set(xlabel="pollution_index", ylabel="cadmium", title="Cadmium tracks pollution")
s = df[(df.pollution_index > 47) & (df.pollution_index < 53)]
for i, c in enumerate(chems):
    ax[1, i].scatter(s[c], s.malignancy, s=10, alpha=.6, color="C1")
    r = stats.pearsonr(s[c], s.malignancy)[0]
    ax[1, i].set(xlabel=c, ylabel="malignancy",
                 title=f"Pollution 47-53 only: {c} (r={r:.2f})")
sc = ax[1, 2].scatter(df.benzene, df.malignancy, c=df.pollution_index, s=6, cmap="viridis")
plt.colorbar(sc, ax=ax[1, 2], label="pollution_index")
ax[1, 2].set(xlabel="benzene", ylabel="malignancy", title="Benzene, coloured by pollution")
plt.tight_layout(); plt.savefig("chemicals_confounding.png", dpi=130)
