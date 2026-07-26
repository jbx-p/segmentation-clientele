"""
generate_synthetic_customers.py

Génère un jeu de données comportemental synthétique de clients bancaires,
avec des profils types (Premium, Digital, Occasionnel, À risque de départ)
délibérément construits pour produire des groupes naturellement séparables
par clustering — sans jamais assigner le segment directement (le clustering
doit le découvrir à partir du comportement).

IMPORTANT : données entièrement synthétiques. Aucune donnée client réelle
n'est utilisée.
"""

import numpy as np
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
N_CLIENTS = 2000

rng = np.random.default_rng(RANDOM_SEED)

# Profils "vérité terrain" utilisés uniquement pour générer un signal réaliste.
# Le clustering ne voit jamais cette colonne "profil_genere" (elle est retirée
# avant modélisation) — elle sert seulement, a posteriori, à vérifier que le
# clustering retrouve une structure cohérente avec la logique de génération.
PROFILS = {
    "Premium":            dict(part=0.15, anciennete=(60, 20), solde=(15000, 5000), nb_transactions=(25, 8),  nb_produits=(4, 1), usage_mobile=(40, 15), plaintes=(0.3, 0.5)),
    "Digital_Actif":       dict(part=0.30, anciennete=(24, 15), solde=(3000, 1500),  nb_transactions=(35, 10), nb_produits=(2, 1), usage_mobile=(85, 10), plaintes=(0.2, 0.4)),
    "Occasionnel":         dict(part=0.35, anciennete=(36, 24), solde=(800, 500),    nb_transactions=(8, 4),   nb_produits=(1, 1), usage_mobile=(30, 20), plaintes=(0.4, 0.6)),
    "Risque_Depart":       dict(part=0.20, anciennete=(48, 30), solde=(500, 400),    nb_transactions=(3, 2),   nb_produits=(1, 1), usage_mobile=(10, 10), plaintes=(2.5, 1.2)),
}


def generate_customers(n=N_CLIENTS) -> pd.DataFrame:
    rows = []
    profil_names = list(PROFILS.keys())
    profil_weights = [PROFILS[p]["part"] for p in profil_names]
    assigned_profiles = rng.choice(profil_names, size=n, p=profil_weights)

    for i, profil in enumerate(assigned_profiles, start=1):
        p = PROFILS[profil]
        anciennete = max(1, rng.normal(*p["anciennete"]))
        solde = max(0, rng.normal(*p["solde"]))
        nb_transactions = max(0, rng.normal(*p["nb_transactions"]))
        nb_produits = max(1, round(rng.normal(*p["nb_produits"])))
        usage_mobile = np.clip(rng.normal(*p["usage_mobile"]), 0, 100)
        plaintes = max(0, rng.poisson(p["plaintes"][0]))

        rows.append({
            "id_client": i,
            "anciennete_mois": round(anciennete, 1),
            "solde_moyen_usd": round(solde, 2),
            "nb_transactions_mois": round(nb_transactions, 1),
            "nb_produits": int(nb_produits),
            "usage_mobile_pct": round(usage_mobile, 1),
            "nb_plaintes_12mois": int(plaintes),
            "profil_genere": profil,  # retiré avant clustering, gardé pour validation
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_customers()
    df.to_csv(DATA_DIR / "clients_comportement.csv", index=False)

    print(f"{len(df)} clients générés")
    print("\nRépartition des profils générés (vérité terrain, pour validation uniquement) :")
    print(df["profil_genere"].value_counts())
    print(f"\nFichier enregistré : {DATA_DIR / 'clients_comportement.csv'}")
