"""
genetic_operators.py
====================
Opérateurs génétiques pour l'Algorithme Mémétique (TSP) :
  - Sélection par Tournoi (Tournament Selection)
  - Croisement OX (Order Crossover) — Davis, 1985
  - Croisement PMX (Partially Mapped Crossover) — Goldberg & Lingle, 1985
  - Mutation par Inversion (Inversion Mutation)
  - Mutation par Échange (Swap Mutation)
  - Elitisme

Ces opérateurs travaillent sur des représentations en permutation,
seule représentation valide pour le TSP (garantit la validité des tournées).
"""

import random
from typing import List, Tuple


Individual = List[int]   # Une tournée = une permutation de 0..n-1
Population = List[Individual]


# ─────────────────────────────────────────────────────────────────────────────
# SÉLECTION
# ─────────────────────────────────────────────────────────────────────────────

def tournament_selection(population: Population,
                         fitnesses: List[float],
                         k: int = 5,
                         rng: random.Random = None) -> Individual:
    """
    Sélection par Tournoi.

    On tire k individus au hasard et on retourne le meilleur.
    Avantage : pression sélective réglable via k (k↑ → pression↑).

    Complexité : O(k)

    Paramètres
    ----------
    population : liste des individus
    fitnesses  : coûts (à minimiser) correspondants
    k          : taille du tournoi

    Retourne
    --------
    Copie du meilleur individu du tournoi
    """
    if rng is None:
        rng = random.Random()
    candidates_idx = rng.sample(range(len(population)), k)
    best_idx = min(candidates_idx, key=lambda i: fitnesses[i])
    return list(population[best_idx])


def roulette_selection(population: Population,
                       fitnesses: List[float],
                       rng: random.Random = None) -> Individual:
    """
    Sélection par Roulette (Fitness-Proportionate Selection).
    Pour minimisation : on inverse les fitnesses.
    """
    if rng is None:
        rng = random.Random()
    max_f = max(fitnesses)
    # Transformation pour minimisation : score = max - cost
    scores = [max_f - f + 1e-9 for f in fitnesses]
    total = sum(scores)
    r = rng.uniform(0, total)
    cumsum = 0
    for idx, s in enumerate(scores):
        cumsum += s
        if cumsum >= r:
            return list(population[idx])
    return list(population[-1])


# ─────────────────────────────────────────────────────────────────────────────
# CROISEMENT
# ─────────────────────────────────────────────────────────────────────────────

def order_crossover(parent1: Individual,
                    parent2: Individual,
                    rng: random.Random = None) -> Tuple[Individual, Individual]:
    """
    Order Crossover (OX) — Davis, 1985.

    Préserve l'ordre relatif des gènes d'un parent tout en intégrant
    les informations de position du second parent.

    Algorithme (pour un enfant) :
    1. Choisir aléatoirement un segment [a, b] de parent1 → copier dans enfant.
    2. Parcourir parent2 à partir de (b+1) en ordre cyclique ;
       insérer les villes non encore présentes dans enfant à partir de (b+1).

    Complexité : O(n)

    Paramètres
    ----------
    parent1, parent2 : deux permutations de même longueur

    Retourne
    --------
    (child1, child2) : deux enfants valides
    """
    if rng is None:
        rng = random.Random()
    n = len(parent1)
    a, b = sorted(rng.sample(range(n), 2))

    def _ox_one(p1, p2):
        child = [-1] * n
        # Copier le segment de p1
        child[a:b + 1] = p1[a:b + 1]
        used = set(child[a:b + 1])
        # Remplir avec l'ordre de p2
        pos = (b + 1) % n
        for gene in (p2[(b + 1 + k) % n] for k in range(n)):
            if gene not in used:
                child[pos] = gene
                used.add(gene)
                pos = (pos + 1) % n
        return child

    return _ox_one(parent1, parent2), _ox_one(parent2, parent1)


def pmx_crossover(parent1: Individual,
                  parent2: Individual,
                  rng: random.Random = None) -> Tuple[Individual, Individual]:
    """
    Partially Mapped Crossover (PMX) — Goldberg & Lingle, 1985.
    Préserve les positions absolues des gènes dans le segment copié.
    """
    if rng is None:
        rng = random.Random()
    n = len(parent1)
    a, b = sorted(rng.sample(range(n), 2))

    def _pmx_one(p1, p2):
        child = [-1] * n
        mapping = {}
        child[a:b + 1] = p1[a:b + 1]
        for i in range(a, b + 1):
            mapping[p1[i]] = p2[i]
        for i in range(n):
            if child[i] == -1:
                val = p2[i]
                while val in mapping:
                    val = mapping[val]
                child[i] = val
        return child

    return _pmx_one(parent1, parent2), _pmx_one(parent2, parent1)


# ─────────────────────────────────────────────────────────────────────────────
# MUTATION
# ─────────────────────────────────────────────────────────────────────────────

def inversion_mutation(individual: Individual,
                       mutation_rate: float = 0.15,
                       rng: random.Random = None) -> Individual:
    """
    Mutation par Inversion (Inversion Mutation / Reverse Sequence Mutation).

    Avec probabilité mutation_rate, on inverse un sous-segment aléatoire.
    C'est l'opérateur de mutation le plus efficace pour le TSP car il
    génère un mouvement 2-opt et préserve la structure globale.

    Complexité : O(n) dans le pire cas
    """
    if rng is None:
        rng = random.Random()
    child = list(individual)
    if rng.random() < mutation_rate:
        a, b = sorted(rng.sample(range(len(child)), 2))
        child[a:b + 1] = child[a:b + 1][::-1]
    return child


def swap_mutation(individual: Individual,
                  mutation_rate: float = 0.15,
                  rng: random.Random = None) -> Individual:
    """
    Mutation par Échange (Swap Mutation).
    Échange deux villes aléatoires. Simple mais moins efficace pour le TSP.
    """
    if rng is None:
        rng = random.Random()
    child = list(individual)
    if rng.random() < mutation_rate:
        i, j = rng.sample(range(len(child)), 2)
        child[i], child[j] = child[j], child[i]
    return child


def scramble_mutation(individual: Individual,
                      mutation_rate: float = 0.1,
                      rng: random.Random = None) -> Individual:
    """
    Mutation par Mélange (Scramble Mutation).
    Mélange aléatoirement un sous-segment → bonne diversification.
    """
    if rng is None:
        rng = random.Random()
    child = list(individual)
    if rng.random() < mutation_rate:
        a, b = sorted(rng.sample(range(len(child)), 2))
        seg = child[a:b + 1]
        rng.shuffle(seg)
        child[a:b + 1] = seg
    return child


# ─────────────────────────────────────────────────────────────────────────────
# ELITISME
# ─────────────────────────────────────────────────────────────────────────────

def elitism(population: Population,
            fitnesses: List[float],
            elite_size: int) -> Tuple[Population, List[float]]:
    """
    Sélectionne les `elite_size` meilleurs individus pour les transmettre
    directement à la génération suivante (sans modification).

    Garantit la monotonie : le meilleur ne peut pas se dégrader.
    """
    sorted_pairs = sorted(zip(fitnesses, population), key=lambda x: x[0])
    elites = [list(ind) for _, ind in sorted_pairs[:elite_size]]
    elite_fits = [f for f, _ in sorted_pairs[:elite_size]]
    return elites, elite_fits


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    rng = random.Random(42)
    p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]
    p2 = [5, 3, 8, 0, 1, 9, 2, 7, 4, 6]
    c1, c2 = order_crossover(p1, p2, rng=rng)
    print(f"Parent 1 : {p1}")
    print(f"Parent 2 : {p2}")
    print(f"Enfant 1 (OX) : {c1}")
    print(f"Enfant 2 (OX) : {c2}")
    assert sorted(c1) == list(range(10)), "OX: enfant 1 invalide!"
    assert sorted(c2) == list(range(10)), "OX: enfant 2 invalide!"
    print("✔ OX croisement valide!")
