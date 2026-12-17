"""Train the clustering models from the two notebooks and save them for the web app.

Run:  python train.py
Creates models/isoko_kmeans.joblib, models/isoko_pca.joblib, models/chuk_kmeans.joblib
and models/metadata.json.
The pipelines repeat the notebooks: median imputation -> StandardScaler -> KMeans(k=3).
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
MODELS = BASE / "models"

ISOKO_FEATURES = ["Age", "MonthlyIncome_RWF", "VisitsPerMonth", "AvgBasket_RWF",
                  "MoMoPayment_Percent", "Distance_km", "Membership_Months"]
CHUK_FEATURES = ["Age_years", "Triage_wait_minutes", "Consultation_minutes",
                 "Lab_tests_count", "Followup_visits_90d", "Pharmacy_items_count"]


def build_pipeline():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=3, random_state=42, n_init=20)),
    ])


def name_isoko(profile):
    """Cluster IDs are arbitrary, so name segments from their mean profiles."""
    names = {}
    high_basket = profile["AvgBasket_RWF"].idxmax()
    names[high_basket] = {
        "name": "Higher-income, high-basket customers",
        "action": "Offer premium ranges and loyalty rewards that make the longer trip worthwhile.",
    }
    rest = profile.drop(index=high_basket)
    frequent = rest["VisitsPerMonth"].idxmax()
    names[frequent] = {
        "name": "Frequent nearby low-spend customers",
        "action": "Use basket-building promotions (bundles, add-on discounts) to raise spend per visit.",
    }
    other = rest.drop(index=frequent).index[0]
    names[other] = {
        "name": "Younger moderate-spend customers with shorter membership",
        "action": "Target retention with MoMo-linked offers and early-membership rewards.",
    }
    return names


def name_chuk(profile):
    names = {}
    intensive = profile["Lab_tests_count"].idxmax()
    names[intensive] = {
        "name": "Longer, investigation-intensive encounters",
        "action": "Review diagnostic workflow, laboratory turnaround and pharmacy coordination.",
    }
    rest = profile.drop(index=intensive)
    followup = rest["Followup_visits_90d"].idxmax()
    names[followup] = {
        "name": "Repeat follow-up encounters",
        "action": "Review appointment coordination and grouped follow-up scheduling, decided by care teams.",
    }
    other = rest.drop(index=followup).index[0]
    names[other] = {
        "name": "Short, lower-resource encounters",
        "action": "Maintain an efficient standard pathway and monitor waiting time.",
    }
    return names


def train(csv_name, features, namer, drop_duplicates=False):
    raw = pd.read_csv(BASE / csv_name)
    df = raw.drop_duplicates().reset_index(drop=True) if drop_duplicates else raw
    X = df[features]
    pipe = build_pipeline()
    labels = pipe.fit_predict(X)
    X_scaled = pipe[:-1].transform(X)
    profile = X.assign(Cluster=labels).groupby("Cluster")[features].mean().round(1)
    names = namer(profile)
    sizes = pd.Series(labels).value_counts().sort_index()
    clusters = {
        int(c): {
            **names[c],
            "size": int(sizes[c]),
            "profile": {f: float(profile.loc[c, f]) for f in features},
        }
        for c in profile.index
    }
    meta = {
        "features": features,
        "defaults": {f: float(X[f].median()) for f in features},
        "rows": int(len(df)),
        "silhouette": round(float(silhouette_score(X_scaled, labels)), 3),
        "davies_bouldin": round(float(davies_bouldin_score(X_scaled, labels)), 3),
        "clusters": clusters,
    }
    return pipe, meta, raw, df, X_scaled, labels


def isoko_extras(raw, df, X_scaled, labels, features):
    """Cleaning summary, choice of k, comparison with hierarchical clustering and PCA."""
    k_selection = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=20).fit(X_scaled)
        k_selection.append({"k": k, "inertia": round(float(km.inertia_), 1),
                            "silhouette": round(float(silhouette_score(X_scaled, km.labels_)), 3),
                            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, km.labels_)), 3)})
    hier = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X_scaled)
    pca = PCA().fit(X_scaled)
    pca2 = PCA(n_components=2).fit(X_scaled)
    coords = pca2.transform(X_scaled)
    return {
        "cleaning": {
            "raw_rows": int(len(raw)),
            "duplicates_removed": int(len(raw) - len(df)),
            "missing_filled": {f: int(df[f].isna().sum()) for f in features if df[f].isna().any()},
        },
        "k_selection": k_selection,
        "hierarchical": {
            "silhouette": round(float(silhouette_score(X_scaled, hier)), 3),
            "davies_bouldin": round(float(davies_bouldin_score(X_scaled, hier)), 3),
            "ari_vs_kmeans": round(float(adjusted_rand_score(labels, hier)), 3),
        },
        "pca": {
            "explained": [round(float(v), 3) for v in pca.explained_variance_ratio_],
            "n_for_80": int(np.argmax(np.cumsum(pca.explained_variance_ratio_) >= 0.80) + 1),
            "points": [[round(float(x), 3), round(float(y), 3), int(c)]
                       for (x, y), c in zip(coords, labels)],
        },
    }, pca2


def main():
    MODELS.mkdir(exist_ok=True)
    isoko_pipe, isoko_meta, *rest = train("isoko_customers.csv", ISOKO_FEATURES, name_isoko,
                                          drop_duplicates=True)
    extras, isoko_pca = isoko_extras(*rest, ISOKO_FEATURES)
    isoko_meta.update(extras)
    chuk_pipe, chuk_meta, *_ = train("chuk_simulated_encounters.csv", CHUK_FEATURES, name_chuk)
    joblib.dump(isoko_pipe, MODELS / "isoko_kmeans.joblib")
    joblib.dump(isoko_pca, MODELS / "isoko_pca.joblib")
    joblib.dump(chuk_pipe, MODELS / "chuk_kmeans.joblib")
    with open(MODELS / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({"isoko": isoko_meta, "chuk": chuk_meta}, f, indent=2)
    for key, meta in (("isoko", isoko_meta), ("chuk", chuk_meta)):
        print(f"{key}: silhouette={meta['silhouette']} davies_bouldin={meta['davies_bouldin']}")
        for c, info in meta["clusters"].items():
            print(f"  cluster {c} ({info['size']}): {info['name']}")


if __name__ == "__main__":
    main()
