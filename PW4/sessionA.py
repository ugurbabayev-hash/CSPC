import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score
)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)

K = 7
DEPTH = 5
THRESHOLD = 0.9


def rmse(y, pred):
    return np.sqrt(mean_squared_error(y, pred))


def adjusted_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(f"figures/{name}.png", dpi=150)
    plt.close()


def show_table(rows, name):
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    table.to_csv(f"results/{name}.csv", index=False)
    return table


# A2 - Data cleaning

df = pd.read_csv("data/concrete.csv")

print("\nA2 - Data cleaning")
print("Duplicates:", df.duplicated().sum())
print("Missing values:\n", df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns="strength")
y = df["strength"]

print("Cleaned shape:", df.shape)
print(df.describe().round(2))

for feature in ["cement", "age"]:
    plt.figure()
    plt.scatter(X[feature], y, alpha=0.5)
    plt.xlabel(feature)
    plt.ylabel("Strength (MPa)")
    save_plot(f"A2_{feature}")


# A3 - Train/test split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

n, p = X_train.shape
print("\nA3 - Train:", n, "Test:", len(X_test))


# A4 - Linear regression

print("\nA4 - Linear regression")

linear = LinearRegression().fit(X_train, y_train)
train_pred = linear.predict(X_train)
test_pred = linear.predict(X_test)
r2 = r2_score(y_train, train_pred)

print("Intercept:", linear.intercept_)
print(pd.Series(linear.coef_, index=X.columns))

show_table([{
    "Train RMSE": rmse(y_train, train_pred),
    "Test RMSE": rmse(y_test, test_pred),
    "Test MAE": mean_absolute_error(y_test, test_pred),
    "Train R2": r2,
    "Adjusted R2": adjusted_r2(r2, n, p),
    "Test R2": r2_score(y_test, test_pred)
}], "A4_linear")

plt.figure()
plt.scatter(X_test["age"], y_test - test_pred, alpha=0.6)
plt.axhline(0, color="red", linestyle="--")
plt.xscale("log")
plt.xlabel("Age (days)")
plt.ylabel("Residual (MPa)")
save_plot("A4_residuals")


# A5 - Polynomial regression

print("\nA5 - Polynomial regression")
rows = []

for degree in range(1, 5):
    model = make_pipeline(
        PolynomialFeatures(degree, include_bias=False),
        StandardScaler(), LinearRegression()
    ).fit(X_train, y_train)

    pt = model.predict(X_train)
    pe = model.predict(X_test)
    p = model[0].n_output_features_
    r2 = r2_score(y_train, pt)

    rows.append({
        "Degree": degree, "Features": p,
        "Train RMSE": rmse(y_train, pt),
        "Test RMSE": rmse(y_test, pe),
        "Train R2": r2,
        "Adjusted R2": adjusted_r2(r2, n, p),
        "Test R2": r2_score(y_test, pe)
    })

show_table(rows, "A5_polynomial")


# A6 - Classification and KNN

print("\nA6 - Classification")

y_class = (y >= 40).astype(int)
print("Class proportions:\n", y_class.value_counts(normalize=True))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2,
    random_state=42, stratify=y_class
)


def knn_model(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(k))


rows = []

for k in [1, 3, 5, 7, 15, 25, 51, 101]:
    model = knn_model(k).fit(Xc_train, c_train)
    rows.append({
        "K": k,
        "Train": model.score(Xc_train, c_train),
        "Test": model.score(Xc_test, c_test)
    })

table = show_table(rows, "A6_knn")

plt.figure()
plt.plot(table["K"], table["Train"], "o-", label="Train")
plt.plot(table["K"], table["Test"], "o-", label="Test")
plt.xscale("log")
plt.xlabel("K")
plt.ylabel("Accuracy")
plt.legend()
save_plot("A6_knn")

knn = knn_model(K).fit(Xc_train, c_train)
raw = KNeighborsClassifier(K).fit(Xc_train, c_train)

print("\nScaled accuracy:", knn.score(Xc_test, c_test))
print("Unscaled accuracy:", raw.score(Xc_test, c_test))

scores = []

for seed in range(5):
    a, b, c, d = train_test_split(
        X, y_class, test_size=0.2,
        random_state=seed, stratify=y_class
    )
    scores.append(knn_model(K).fit(a, c).score(b, d))

print("Five splits:", np.round(scores, 4))
print("Mean:", np.mean(scores))
print("STD:", np.std(scores, ddof=1))
print("Spread:", max(scores) - min(scores))


# A6 - Decision tree

print("\nDecision tree")
rows = []

for depth in [1, 2, 3, 4, 5, 6, 8, None]:
    model = DecisionTreeClassifier(
        criterion="entropy", max_depth=depth, random_state=0
    ).fit(Xc_train, c_train)

    rows.append({
        "Depth": str(depth),
        "Leaves": model.get_n_leaves(),
        "Train": model.score(Xc_train, c_train),
        "Test": model.score(Xc_test, c_test)
    })

table = show_table(rows, "A6_tree")

plt.figure()
plt.plot(table["Depth"], table["Train"], "o-", label="Train")
plt.plot(table["Depth"], table["Test"], "o-", label="Test")
plt.xlabel("Maximum depth")
plt.ylabel("Accuracy")
plt.legend()
save_plot("A6_tree")

tree = DecisionTreeClassifier(
    criterion="entropy", max_depth=DEPTH, random_state=0
).fit(Xc_train, c_train)

print(export_text(tree, feature_names=list(X.columns), max_depth=2))


# A7 - Classification metrics

def metrics(name, pred):
    tn, fp, fn, tp = confusion_matrix(
        c_test, pred, labels=[0, 1]
    ).ravel()

    return {
        "Model": name,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": accuracy_score(c_test, pred),
        "Precision": precision_score(c_test, pred, zero_division=0),
        "Recall": recall_score(c_test, pred, zero_division=0),
        "F1": f1_score(c_test, pred, zero_division=0)
    }


print("\nA7 - Metrics")

proba = knn.predict_proba(Xc_test)[:, 1]

show_table([
    metrics("KNN", knn.predict(Xc_test)),
    metrics("Decision tree", tree.predict(Xc_test)),
    metrics(f"KNN threshold {THRESHOLD}", proba >= THRESHOLD)
], "A_metrics")

print("\nThreshold comparison")

rows = [
    metrics(f"Threshold {t}", proba >= t)
    for t in [0.3, 0.5, 0.7, 0.9]
]

show_table(rows, "A7_thresholds")


# A8 - Feature importance

print("\nA8 - Feature importance")

scaled_linear = make_pipeline(
    StandardScaler(), LinearRegression()
).fit(X_train, y_train)

pk = permutation_importance(
    knn, Xc_test, c_test,
    scoring="f1", n_repeats=20, random_state=0
)

pt = permutation_importance(
    tree, Xc_test, c_test,
    scoring="f1", n_repeats=20, random_state=0
)

importance = pd.DataFrame({
    "Raw coefficient": linear.coef_,
    "Scaled coefficient": scaled_linear[-1].coef_,
    "Tree importance": tree.feature_importances_,
    "KNN permutation": pk.importances_mean,
    "Tree permutation": pt.importances_mean
}, index=X.columns)

print(importance.round(4))
importance.to_csv("results/A8_importance.csv")

for col in ["Scaled coefficient", "Tree importance", "KNN permutation"]:
    plt.figure()
    importance[col].plot.barh()
    plt.title(col)
    save_plot("A8_" + col.replace(" ", "_").lower())


# Bonus - Physics-based features

print("\nBonus - Physics features")

Xp = X.copy()
Xp["age"] = np.log(Xp["age"])

for use_ratio in [False, True]:
    if use_ratio:
        Xp["water"] = Xp["water"] / (
            Xp["cement"] + Xp["slag"] + Xp["ash"]
        )

    model = LinearRegression().fit(Xp.loc[X_train.index], y_train)
    score = model.score(Xp.loc[X_test.index], y_test)

    print("Log age + w/b" if use_ratio else "Log age",
          "| Features:", Xp.shape[1], "| Test R2:", score)

print("\nSession A completed.")