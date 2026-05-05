# 🧠 Algorithme Mémétique pour le TSP
### Master I – Recherche Opérationnelle | MARPOC | USTHB 2025-2026

> **Méthode :** Algorithme Génétique (OX) + Recherche Locale 2-opt  
> **Problème :** Travelling Salesman Problem (TSP)  
> **Résultats :** ER% moyen < 1% sur berlin52, < 0.7% sur eil51

---

## 📊 Résultats Clés

| Instance | n | BKS | Meilleur trouvé | ER% Best | ER% Moy |
|----------|---|-----|-----------------|----------|---------|
| berlin52 | 52 | 7542 | 7544.4 | **0.03%** | 0.03% |
| eil51    | 51 | 426  | 428.9  | **0.67%** | 0.69% |

---

## 🗂️ Structure du projet

```
memetic_algorithm/
├── main.py              # Point d'entrée – batch runner – export CSV/JSON
├── tsp_parser.py        # Lecture TSPLIB, matrice distances, nearest neighbor
├── local_search.py      # 2-opt complet, 2-opt rapide (first-improvement), Or-opt
├── genetic_operators.py # OX crossover, Inversion mutation, Tournoi, Elitisme
├── memetic.py           # Classe MemeticAlgorithm – boucle principale AM
├── visualization.py     # Convergence, boxplots, cartes de tournées
├── berlin52.tsp         # Instance TSPLIB (52 villes, opt=7542)
├── eil51.tsp            # Instance TSPLIB (51 villes, opt=426)
└── results/
    ├── results.csv      # Tableau résultats exporté
    └── real_results.json
```

---

## ⚙️ Installation

```bash
git clone https://github.com/VOTRE_NOM/memetic-tsp-marpoc.git
cd memetic-tsp-marpoc
pip install numpy matplotlib scipy
```

---

## 🚀 Utilisation

### Exécution rapide (instance unique)
```bash
python main.py --instances berlin52.tsp --pop_size 80 --max_gen 500
```

### Batch 30 runs sur plusieurs instances
```bash
python main.py \
    --instances berlin52.tsp eil51.tsp \
    --n_runs 30 \
    --pop_size 80 \
    --max_gen 500 \
    --output_csv resultats_am.csv
```

### Test unitaire de chaque module
```bash
python tsp_parser.py        # Test lecture + distances
python genetic_operators.py # Test OX crossover
python local_search.py      # Test 2-opt
python memetic.py           # Test AM complet (n=30 aléatoire)
```

---

## 🧬 Architecture de l'Algorithme Mémétique

```
Initialisation : Greedy (PlusProchVoisin + 2-opt) + (μ-1) solutions aléatoires
│
└── BOUCLE (g = 1 à G_max)
    │
    ├── Élitisme : conserver les e meilleurs individus
    ├── Sélection par Tournoi (k=5)
    ├── Croisement OX (p_c = 0.85)
    ├── Mutation Inversion (p_m = 0.15)
    ├── 2-opt rapide sur chaque enfant
    │
    └── Si (g % f_RL == 0) → 2-opt complet sur toute la population
```

### Paramètres par défaut

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `pop_size` | 80 | Taille de la population |
| `max_gen` | 500 | Nombre maximal de générations |
| `crossover_rate` | 0.85 | Probabilité de croisement OX |
| `mutation_rate` | 0.15 | Probabilité de mutation inversion |
| `tournament_k` | 5 | Taille du tournoi |
| `elite_rate` | 0.10 | Fraction d'élites (10%) |
| `ls_freq` | 10 | Fréquence RL globale (toutes les N gén.) |

---

## 📈 Opérateurs Génétiques

### Croisement OX (Order Crossover)
```
Parent 1 : [1, 2, | 3, 4, 5, | 6, 7, 8, 9]
Parent 2 : [5, 3,   8, 1, 9,   2, 6, 4, 7]
Enfant   : [8, 1, | 3, 4, 5, | 9, 2, 6, 7]
                    ↑ segment copié de P1
```

### Mutation par Inversion
```
Avant  : [0, 3, 7, 1, 5, 9, 4, 8, 2, 6]
Après  : [0, 3, 7, 1, 9, 5, 4, 8, 2, 6]  ← segment [4..5] inversé
```

### Mouvement 2-opt
```
Avant  : ... → i → (i+1) → ... → j → (j+1) → ...
Après  : ... → i → j → ... → (i+1) → (j+1) → ...
Gain   : Δ = d(i,i+1) + d(j,j+1) - d(i,j) - d(i+1,j+1) > 0
```

---

## 📁 Format d'entrée (TSPLIB)

```
NAME: berlin52
TYPE: TSP
DIMENSION: 52
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION
1  565.0  575.0
2   25.0  185.0
...
EOF
```

Télécharger d'autres instances : http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/

---

## 📚 Références

- Moscato, P. (1989). *On evolution, search, optimization, genetic algorithms and martial arts: Towards memetic algorithms*. Caltech C3P Report 826.
- Davis, L. (1985). *Applying adaptive algorithms to epistatic domains*. IJCAI.
- Reinelt, G. (1991). *TSPLIB – A traveling salesman problem library*. ORSA Journal on Computing.
- Merz, P. & Freisleben, B. (1997). *Genetic local search for the TSP: New results*. IEEE ICEC.
- Lin, S. & Kernighan, B.W. (1973). *An effective heuristic algorithm for the TSP*. Operations Research.

---

## 👥 Équipe

**Encadrant :** M. YAGOUNI  
**Module :** MARPOC – Méthodes Approchées pour la Résolution des Problèmes d'Optimisation Combinatoire  
**Niveau :** Master I – Recherche Opérationnelle  
**Institution :** USTHB – Département de Recherche Opérationnelle – 2025-2026

---

## 📄 Licence

Ce projet est réalisé dans le cadre académique de l'USTHB. Utilisation libre pour des fins pédagogiques.
