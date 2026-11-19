import pandas as pd, numpy as np
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

df = pd.read_csv("heart.csv")
print(df.shape); print(df.head())
cols = ["age", "chol", "trestbps", "thalach"]
cont = df[cols]


fig, ax = plt.subplots(2, 2, figsize=(10, 7))
for a, c in zip(ax.ravel(), cols):
    a.hist(df[c], bins=20, edgecolor="k"); a.set(title=c, xlabel=c, ylabel="count")
plt.tight_layout(); plt.savefig("heart_distributions.png", dpi=130)


fig, ax = plt.subplots(2, 2, figsize=(10, 7))
print("\nNormality checks")
normal = {}
for a, c in zip(ax.ravel(), cols):
    stats.probplot(df[c], dist="norm", plot=a); a.set_title(f"Q-Q plot: {c}")
    W, p = stats.shapiro(df[c])
    normal[c] = p > 0.05
    print(f"{c:9s} Shapiro W={W:.3f} p={p:.4f} skew={stats.skew(df[c]):.2f} "
          f"kurt={stats.kurtosis(df[c]):.2f}  -> {'normal' if normal[c] else 'NOT normal'}")
plt.tight_layout(); plt.savefig("heart_qq.png", dpi=130)


d = df[df.target == 1]["thalach"]; h = df[df.target == 0]["thalach"]
print("\nn disease/healthy:", len(d), len(h))
if normal["thalach"]:
    t, p = stats.ttest_ind(d, h, equal_var=False)       
    print(f"Welch t-test: t={t:.2f}, p={p:.3g}")
else:
    U, p = stats.mannwhitneyu(d, h, alternative="two-sided")
    print(f"Mann-Whitney U={U:.0f}, p={p:.3g}")

print("Welch (for reference):", stats.ttest_ind(d, h, equal_var=False))
print("Mann-Whitney (for reference):", stats.mannwhitneyu(d, h))


means = [d.mean(), h.mean()]
sems = [stats.sem(d), stats.sem(h)]
cis = [1.96 * s for s in sems]
for name, m, s, ci in zip(["disease", "healthy"], means, sems, cis):
    print(f"{name:8s} mean={m:.2f}  SEM={s:.2f}  95%CI=[{m-ci:.2f}, {m+ci:.2f}]")
plt.figure(figsize=(5, 5))
plt.errorbar([0, 1], means, yerr=cis, fmt="o", capsize=8, markersize=9)
plt.xticks([0, 1], ["disease", "healthy"]); plt.xlim(-.5, 1.5)
plt.ylabel("mean thalach (bpm) +/- 95% CI"); plt.title("Max heart rate by group")
plt.tight_layout(); plt.savefig("heart_thalach_means.png", dpi=130)


r, p = stats.pearsonr(df.age, df.thalach)
rho, p2 = stats.spearmanr(df.age, df.thalach)
print(f"\nPearson r={r:.3f} (p={p:.2g});  Spearman rho={rho:.3f} (p={p2:.2g})")
plt.figure(figsize=(6, 5))
plt.scatter(df.age, df.thalach, s=14, alpha=.6)
m, b = np.polyfit(df.age, df.thalach, 1)
x = np.linspace(df.age.min(), df.age.max(), 50); plt.plot(x, m * x + b, "r")
plt.xlabel("age"); plt.ylabel("thalach"); plt.title(f"age vs thalach (r={r:.2f})")
plt.tight_layout(); plt.savefig("heart_age_thalach.png", dpi=130)


for col in ["target", "sex"]:
    if col in df:
        pr = df[col].value_counts(normalize=True)
        H = -(pr * np.log2(pr)).sum()
        print(f"\n{col}: proportions\n{pr.round(3)}\nentropy = {H:.3f} bits (max = {np.log2(len(pr)):.3f})")
