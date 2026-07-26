# Méthodologie

## 1. Nature des données

Données entièrement synthétiques (`src/generate_synthetic_customers.py`), avec quatre
profils comportementaux générés (Premium, Digital_Actif, Occasionnel, Risque_Depart). Le
clustering ne voit jamais cette étiquette de génération — elle sert uniquement, après coup,
à valider que le clustering retrouve une structure cohérente.

## 2. Choix du nombre de segments (k) : un arbitrage assumé

Le score de silhouette est optimal à **k=3** (0.408), mais à k=3 les segments "Occasionnel"
et "Risque_Depart" fusionnent en un seul cluster. Or, identifier spécifiquement les clients
à risque de départ est précisément l'objectif métier le plus actionnable de ce type
d'analyse pour une banque.

**k=4 est donc retenu volontairement**, malgré un score de silhouette légèrement inférieur
(0.382). C'est un choix méthodologique assumé : la statistique pure indique 3, mais
l'utilité métier justifie 4. En entretien, ce point est une bonne illustration qu'un score
optimal au sens statistique n'est pas toujours le choix optimal au sens métier — et qu'un
bon data analyst sait quand s'en écarter, à condition de le documenter et de le justifier.

## 3. Bugs de nommage des segments rencontrés et corrigés

Deux bugs distincts sont survenus dans la fonction `name_segments()`, tous deux détectés
par des tests automatisés plutôt que par relecture visuelle — un exemple concret de
l'utilité des tests même sur une logique en apparence simple.

### 3.1 Seuils instables (médiane calculée sur seulement 4 valeurs)

**Symptôme** : sur 4 clusters attendus, seuls 2 noms distincts étaient produits.
**Cause** : les seuils de décision (ex. "solde élevé") étaient calculés comme la médiane
des 4 moyennes de cluster elles-mêmes, une référence statistiquement instable sur un
échantillon aussi petit, qui pouvait faire basculer l'ordre d'évaluation des conditions.
**Correction** : les seuils sont désormais calculés sur l'ensemble du jeu de données
(2000 clients), une référence beaucoup plus stable.

### 3.2 Seuil dégénéré pour une variable de comptage asymétrique

**Symptôme** : après la première correction, toujours seulement 2 noms distincts produits.
**Cause** : la médiane du nombre de plaintes sur l'ensemble du jeu de données vaut **0**
(la majorité des clients n'ont aucune plainte) — un seuil dégénéré qui rendait la condition
"plaintes > seuil" vraie pour la quasi-totalité des clusters, indépendamment de leur profil
réel.
**Correction** : utilisation de la **moyenne** plutôt que la médiane comme seuil pour ce
type de variable fortement asymétrique.

### 3.3 Condition trop restrictive sur le segment "Digital_Actif"

**Symptôme** : un cluster à forte utilisation mobile (84,5 %) était classé "Premium" au lieu
de "Digital_Actif".
**Cause** : une condition additionnelle (solde inférieur à la moyenne) avait été ajoutée par
excès de prudence à la règle "Digital_Actif", excluant à tort les clients numériques actifs
disposant d'un solde confortable.
**Correction** : suppression de cette condition additionnelle ; l'usage mobile élevé est un
signal suffisant en lui-même, évalué avant la règle "Premium" dans la chaîne de priorité.

Un test de non-régression (`test_name_segments_produces_four_distinct_names`) garantit
qu'un jeu de profils clairement séparés produit bien 4 noms distincts.

## 4. Résultats de validation croisée

Comparaison entre le profil généré (vérité terrain) et le segment découvert par le
clustering, sur 2000 clients :

| Profil généré | Segment majoritairement attribué | Taux de correspondance |
|---|---|---|
| Digital_Actif | Digital_Actif | 599/601 (99,7%) |
| Premium | Premium | 282/296 (95,3%) |
| Occasionnel | Occasionnel | 663/690 (96,1%) |
| Risque_Depart | Risque_Depart | 292/413 (70,7%) |

Le taux plus faible pour "Risque_Depart" (70,7%, le reste étant classé "Occasionnel") reflète
un chevauchement réel et attendu entre ces deux profils : tous deux présentent une faible
activité transactionnelle, et seul le nombre de plaintes les distingue clairement — un signal
plus faible que les écarts de solde ou d'usage mobile qui séparent nettement les deux autres
segments. Ce n'est pas un défaut du clustering, mais une caractéristique honnête des données.

## 5. Limites du projet

- Les données étant synthétiques, ces segments ne peuvent pas être utilisés tels quels pour
  une segmentation réelle ; ils démontrent une méthodologie transférable.
- Le chevauchement entre "Occasionnel" et "Risque_Depart" suggère que, sur des données
  réelles, une variable supplémentaire (ex. tendance récente d'activité plutôt qu'un
  instantané) améliorerait probablement la séparation.
- K-Means suppose des clusters de forme sphérique ; une méthode comme DBSCAN ou un mélange
  gaussien pourrait mieux capturer des segments de forme irrégulière, à explorer en
  prolongement de ce projet.
