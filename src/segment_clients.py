"""
segment_clients.py

Segmente les clients par K-Means à partir de leur comportement (ancienneté,
solde, transactions, produits détenus, usage mobile, plaintes), détermine le
nombre optimal de segments (méthode du coude + score de silhouette), puis
caractérise et nomme chaque segment de façon interprétable pour un usage métier.

Usage : python src/segment_clients.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "clients_comportement.csv"
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

FEATURES = [
    "anciennete_mois", "solde_moyen_usd", "nb_transactions_mois",
    "nb_produits", "usage_mobile_pct", "nb_plaintes_12mois",
]


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Données introuvables. Exécutez d'abord :\n"
            "  python src/generate_synthetic_customers.py"
        )
    return pd.read_csv(DATA_PATH)


def find_optimal_k(X_scaled: np.ndarray, k_range=range(2, 9)) -> dict:
    """Calcule l'inertie (méthode du coude) et le score de silhouette pour
    plusieurs valeurs de k, et sauvegarde les graphiques de diagnostic."""
    inerties = []
    silhouettes = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
        labels = km.fit_predict(X_scaled)
        inerties.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(list(k_range), inerties, marker="o")
    axes[0].set_xlabel("Nombre de clusters (k)")
    axes[0].set_ylabel("Inertie")
    axes[0].set_title("Méthode du coude")

    axes[1].plot(list(k_range), silhouettes, marker="o", color="firebrick")
    axes[1].set_xlabel("Nombre de clusters (k)")
    axes[1].set_ylabel("Score de silhouette")
    axes[1].set_title("Score de silhouette par k")

    fig.savefig(REPORTS_DIR / "fig_choix_k.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    best_k = list(k_range)[int(np.argmax(silhouettes))]
    return {"k_range": list(k_range), "inerties": inerties, "silhouettes": silhouettes, "best_k": best_k}


def name_segments(profile_df: pd.DataFrame, full_df: pd.DataFrame) -> dict:
    """Attribue un nom métier à chaque cluster à partir de ses caractéristiques
    moyennes.

    NOTE TECHNIQUE (second bug corrigé) : la première tentative de correction
    utilisait la médiane de l'ensemble du jeu de données comme seuil. Pour une
    variable de comptage fortement asymétrique comme le nombre de plaintes
    (la majorité des clients ont zéro plainte), la médiane vaut 0 — un seuil
    dégénéré qui rendait la condition presque toujours vraie. La moyenne du
    jeu de données est utilisée à la place, un seuil bien mieux adapté à ce
    type de distribution.
    """
    seuil_solde = full_df["solde_moyen_usd"].mean()
    seuil_produits = full_df["nb_produits"].mean()
    seuil_transactions = full_df["nb_transactions_mois"].mean()
    seuil_plaintes = full_df["nb_plaintes_12mois"].mean()
    seuil_mobile = full_df["usage_mobile_pct"].mean()

    names = {}
    for cluster_id, row in profile_df.iterrows():
        if row["nb_plaintes_12mois"] > seuil_plaintes and row["nb_transactions_mois"] < seuil_transactions:
            names[cluster_id] = "Risque_Depart"
        elif row["usage_mobile_pct"] > seuil_mobile:
            names[cluster_id] = "Digital_Actif"
        elif row["solde_moyen_usd"] > seuil_solde and row["nb_produits"] >= seuil_produits:
            names[cluster_id] = "Premium"
        else:
            names[cluster_id] = "Occasionnel"
    return names


def run_segmentation():
    df = load_data()
    X = df[FEATURES]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Recherche du nombre optimal de segments (k)...")
    k_search = find_optimal_k(X_scaled)
    silhouette_optimal_k = k_search["best_k"]
    print(f"k optimal selon le score de silhouette : {silhouette_optimal_k}")

    # --- Arbitrage statistique vs. actionnabilité métier ---
    # Le score de silhouette est marginalement meilleur à k=3 (0.408) qu'à k=4
    # (0.382), mais à k=3, les segments "Occasionnel" et "À risque de départ"
    # sont fusionnés en un seul cluster (voir docs/methodology.md pour le détail
    # du tableau croisé). Cette fusion masque un segment pourtant hautement
    # actionnable pour une banque (identifier spécifiquement les clients à
    # risque de départ). k=4 est donc retenu ici volontairement, malgré un
    # score de silhouette légèrement inférieur : un léger compromis statistique
    # est jugé acceptable au regard du gain en utilité métier.
    best_k = 4
    print(f"k retenu pour l'analyse finale : {best_k} "
          f"(choix métier assumé — voir docs/methodology.md)")

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_SEED, n_init=10)
    df["cluster"] = kmeans.fit_predict(X_scaled)

    silhouette = silhouette_score(X_scaled, df["cluster"])
    print(f"Score de silhouette final : {silhouette:.3f}")

    profile = df.groupby("cluster")[FEATURES].mean().round(1)
    print("\nProfil moyen par cluster :")
    print(profile)

    segment_names = name_segments(profile, df)
    df["segment"] = df["cluster"].map(segment_names)

    print("\nTaille des segments :")
    print(df["segment"].value_counts())

    if "profil_genere" in df.columns:
        crosstab = pd.crosstab(df["profil_genere"], df["segment"])
        print("\nTableau croisé : profil généré (vérité terrain) vs. segment découvert :")
        print(crosstab)

    pca = PCA(n_components=2, random_state=RANDOM_SEED)
    X_pca = pca.fit_transform(X_scaled)
    variance_expliquee = pca.explained_variance_ratio_.sum()

    fig, ax = plt.subplots(figsize=(8, 6))
    for segment in df["segment"].unique():
        mask = df["segment"] == segment
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1], label=segment, alpha=0.6, s=20)
    ax.set_xlabel("Composante principale 1")
    ax.set_ylabel("Composante principale 2")
    ax.set_title(f"Segmentation client (PCA, {variance_expliquee:.0%} de variance expliquée)")
    ax.legend()
    fig.savefig(REPORTS_DIR / "fig_segments_pca.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    profile_named = profile.copy()
    profile_named.index = [segment_names[i] for i in profile_named.index]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feature in zip(axes.flat, FEATURES):
        profile_named[feature].plot(kind="bar", ax=ax, color="navy")
        ax.set_title(feature)
        ax.set_xlabel("")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.suptitle("Profil moyen par segment")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "fig_profils_segments.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    df.to_csv(REPORTS_DIR / "clients_segmentes.csv", index=False)
    print(f"\nGraphiques et résultats enregistrés dans : {REPORTS_DIR}")

    return df, profile, silhouette


if __name__ == "__main__":
    run_segmentation()
