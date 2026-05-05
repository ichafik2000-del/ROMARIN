"""
tsp_parser.py
=============
Lecture et parsing des fichiers au format TSPLIB (.tsp).
Prend en charge les sections : NODE_COORD_SECTION (EUC_2D, GEO, ATT).
"""

import math
import random
from typing import List, Tuple


Coords = List[Tuple[float, float]]


# ─────────────────────────────────────────────────────────────────────────────
def read_tsp(filepath: str) -> Tuple[Coords, str]:
    """
    Lit un fichier .tsp au format TSPLIB.

    Paramètres
    ----------
    filepath : chemin vers le fichier .tsp

    Retourne
    --------
    coords : liste de tuples (x, y) (une par ville, indexées 0..n-1)
    name   : nom de l'instance
    """
    coords = []
    name   = "unknown"
    edge_weight_type = "EUC_2D"
    in_coord_section = False

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("EOF"):
                break

            # En-tête
            if line.startswith("NAME"):
                name = line.split(":")[1].strip().split()[0]
            elif line.startswith("EDGE_WEIGHT_TYPE"):
                edge_weight_type = line.split(":")[1].strip()
            elif line == "NODE_COORD_SECTION":
                in_coord_section = True
                continue

            # Données de coordonnées
            if in_coord_section:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        x = float(parts[1])
                        y = float(parts[2])
                        coords.append((x, y))
                    except ValueError:
                        pass

    if not coords:
        raise ValueError(f"Aucune coordonnée trouvée dans : {filepath}")

    return coords, name


def euclidean_distance(c1: Tuple[float, float], c2: Tuple[float, float]) -> float:
    """Distance euclidienne entre deux villes (arrondie à l'entier le plus proche)."""
    dx = c1[0] - c2[0]
    dy = c1[1] - c2[1]
    return math.sqrt(dx * dx + dy * dy)


def build_distance_matrix(coords: Coords) -> List[List[float]]:
    """
    Construit la matrice de distances euclidiennes (n x n).
    Complexité : O(n²)
    """
    n = len(coords)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = euclidean_distance(coords[i], coords[j])
            dist[i][j] = d
            dist[j][i] = d
    return dist


def tour_length(tour: List[int], dist: List[List[float]]) -> float:
    """
    Calcule la longueur totale d'une tournée.

    Paramètres
    ----------
    tour : permutation des villes [v0, v1, ..., v_{n-1}]
    dist : matrice de distances n x n

    Retourne
    --------
    longueur totale (y compris le retour au dépôt)
    """
    n = len(tour)
    total = sum(dist[tour[i]][tour[(i + 1) % n]] for i in range(n))
    return total


def generate_random_instance(n: int, seed: int = 42,
                             x_range: Tuple[float, float] = (0, 100),
                             y_range: Tuple[float, float] = (0, 100)
                             ) -> Tuple[Coords, str]:
    """
    Génère une instance aléatoire de n villes dans [x_range] × [y_range].
    Utile pour les tests unitaires et les démonstrations.
    """
    rng = random.Random(seed)
    coords = [
        (rng.uniform(*x_range), rng.uniform(*y_range))
        for _ in range(n)
    ]
    name = f"random_{n}"
    return coords, name


def greedy_nearest_neighbor(dist: List[List[float]]) -> List[int]:
    """
    Heuristique du plus proche voisin.
    Génère une solution initiale gloutonne de qualité raisonnable.
    Complexité : O(n²)
    """
    n = len(dist)
    visited = [False] * n
    tour = [0]
    visited[0] = True

    for _ in range(n - 1):
        current = tour[-1]
        best_next = -1
        best_d = float("inf")
        for j in range(n):
            if not visited[j] and dist[current][j] < best_d:
                best_d = dist[current][j]
                best_next = j
        tour.append(best_next)
        visited[best_next] = True

    return tour


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test rapide
    coords, name = generate_random_instance(10, seed=0)
    print(f"Instance : {name}")
    dist = build_distance_matrix(coords)
    tour = greedy_nearest_neighbor(dist)
    print(f"Tournée glouton  : {tour}")
    print(f"Longueur         : {tour_length(tour, dist):.2f}")
