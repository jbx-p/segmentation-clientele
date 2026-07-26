# Segmentation Client Bancaire par Clustering (K-Means)

**Auteur :** Joel Bumba
**Contact :** joelbumbatshivungiya@gmail.com | [LinkedIn](https://www.linkedin.com/in/joel-bumba-66ba9321a/)

## Objectif du projet

Segmenter des clients bancaires en groupes comportementaux homogènes et actionnables
(Premium, Digital Actif, Occasionnel, Risque de Départ) à partir de données comportementales,
sans étiquette prédéfinie — une technique **non supervisée**, complémentaire à la
classification supervisée utilisée dans mon projet de scoring de crédit.

> **Note sur les données** : entièrement synthétiques, avec une relation comportementale
> volontairement construite entre les variables et 4 profils clients (voir
> `docs/methodology.md`). Aucune donnée client réelle n'est utilisée.

## Zéro dépendance serveur

Ce projet ne nécessite **aucune base de données, aucun serveur, aucune connexion internet**.
Uniquement Python et les bibliothèques listées dans `requirements.txt`.

## Ce que ce projet démontre

| Compétence | Où la voir |
|---|---|
| Clustering non supervisé (K-Means) | `src/segment_clients.py` |
| Choix rigoureux du nombre de clusters (méthode du coude, silhouette) | `src/segment_clients.py`, `reports/fig_choix_k.png` |
| Arbitrage assumé entre optimum statistique et utilité métier | `docs/methodology.md` |
| Réduction de dimension et visualisation (PCA) | `src/segment_clients.py`, `reports/fig_segments_pca.png` |
| Traduction de clusters en profils métier nommés | `src/segment_clients.py` |
| Tests automatisés et non-régression (3 bugs réels documentés) | `tests/`, `docs/methodology.md` |

## Structure du dépôt

```
segmentation-clientele/
├── data/                     # Données générées (non versionnées)
├── src/
│   ├── generate_synthetic_customers.py
│   └── segment_clients.py
├── reports/                  # Graphiques générés (versionnés)
├── tests/
│   └── test_segmentation.py
├── docs/
│   └── methodology.md
├── requirements.txt
├── .gitignore
└── README.md
```

## Comment reproduire ce projet

```bash
git clone https://github.com/jbx-p/segmentation-clientele.git
cd segmentation-clientele

python -m venv venv
source venv/bin/activate      # Windows : venv\Scripts\activate
pip install -r requirements.txt

python src/generate_synthetic_customers.py
python src/segment_clients.py

pytest tests/ -v
```

## Résultats obtenus

- **2000 clients** segmentés en 4 groupes actionnables
- **95-99% de correspondance** avec les profils générés pour 3 des 4 segments ; ~71% pour le
  segment "Risque de Départ", un chevauchement réel et documenté avec le segment
  "Occasionnel" (voir `docs/methodology.md`)
- Score de silhouette de 0.382 pour la solution retenue (k=4), un choix métier assumé face
  à un optimum statistique légèrement supérieur à k=3

## Licence

Projet publié à des fins de démonstration technique et pédagogique.
