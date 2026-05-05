"""
memetic.py
==========
Algorithme Mémétique principal (MA = GA + Recherche Locale 2-opt).

L'Algorithme Mémétique combine :
  1. Un Algorithme Génétique (GA) pour l'exploration globale (diversification).
  2. Une Recherche Locale 2-opt pour l'exploitation locale (intensification).

Référence fondatrice :
  Moscato, P. (1989). On evolution, search, optimization, genetic algorithms
  and martial arts: Towards memetic algorithms. Caltech Concurrent Computation
  Program, Report 826.

Structure de l'algorithme :
─────────────────────────────────────────────────────
  Entrée : instance TSP, paramètres
  Initialisation : population (greedy + aléatoire)
  TANT QUE critère d'arrêt non atteint FAIRE
    1. Sélection (Tournoi)
    2. Croisement (OX) avec prob. crossover_rate
    3. Mutation (Inversion) avec prob. mutation_rate
    4. Si gen % ls_freq == 0 : Recherche Locale 2-opt sur toute la pop.
       Sinon                  : 2-opt seulement sur les enfants
    5. Elitisme : conserver les elite_size meilleurs
    6. Remplacement : nouvelle génération
    7. Mise à jour de la meilleure solution globale
  FIN TANT QUE
  Retour : meilleure solution, historique de convergence
─────────────────────────────────────────────────────
"""

import random
from typing import List, Tuple

from tsp_parser import (
    build_distance_matrix, tour_length,
    greedy_nearest_neighbor, Coords
)
from local_search import two_opt, two_opt_fast
from genetic_operators import (
    tournament_selection, order_crossover,
    inversion_mutation, elitism
)

Individual = List[int]
History    = List[dict]


class MemeticAlgorithm:
    """
    Algorithme Mémétique pour le TSP.

    Attributs
    ---------
    coords         : coordonnées des villes
    dist           : matrice de distances pré-calculée
    n              : nombre de villes
    pop_size       : taille de la population
    max_gen        : nombre maximal de générations
    elite_rate     : fraction d'élites
    crossover_rate : probabilité de croisement OX
    mutation_rate  : probabilité de mutation par inversion
    tournament_k   : taille du tournoi
    ls_freq        : fréquence de la recherche locale globale
    rng            : générateur aléatoire (reproductibilité)
    verbose        : afficher la progression
    """

    def __init__(self,
                 coords: Coords,
                 pop_size: int = 80,
                 max_gen: int = 500,
                 elite_rate: float = 0.10,
                 crossover_rate: float = 0.85,
                 mutation_rate: float = 0.15,
                 tournament_k: int = 5,
                 ls_freq: int = 10,
                 seed: int = 42,
                 verbose: bool = True):
        # Données du problème
        self.coords   = coords
        self.dist     = build_distance_matrix(coords)
        self.n        = len(coords)

        # Paramètres GA
        self.pop_size       = pop_size
        self.max_gen        = max_gen
        self.elite_size     = max(1, int(elite_rate * pop_size))
        self.crossover_rate = crossover_rate
        self.mutation_rate  = mutation_rate
        self.tournament_k   = tournament_k
        self.ls_freq        = ls_freq
        self.verbose        = verbose

        # Reproductibilité
        self.rng = random.Random(seed)

        # Meilleure solution globale
        self.best_tour: Individual = []
        self.best_cost: float = float("inf")

    # ─────────────────────────────────────────────────────────────────────
    def _init_population(self) -> List[Individual]:
        """
        Initialise la population avec :
          - 1 solution gloutonne (plus proche voisin)
          - (pop_size - 1) solutions aléatoires améliorées par 2-opt
        """
        pop = []
        # Solution gloutonne
        greedy = greedy_nearest_neighbor(self.dist)
        greedy = two_opt_fast(greedy, self.dist, max_no_improve=20)
        pop.append(greedy)

        # Solutions aléatoires + 2-opt léger
        base = list(range(self.n))
        for _ in range(self.pop_size - 1):
            ind = list(base)
            self.rng.shuffle(ind)
            # Légère amélioration initiale (2-opt, 5 itérations seulement)
            ind = two_opt_fast(ind, self.dist, max_no_improve=5)
            pop.append(ind)

        return pop

    def _evaluate(self, population: List[Individual]) -> List[float]:
        """Évalue tous les individus de la population."""
        return [tour_length(ind, self.dist) for ind in population]

    def _local_search_population(self,
                                 population: List[Individual],
                                 fitnesses: List[float],
                                 full: bool = False) -> Tuple[List[Individual], List[float]]:
        """
        Applique 2-opt à chaque individu de la population.
        Si full=True  : 2-opt complet (coûteux, utilisé à basse fréquence).
        Si full=False : 2-opt rapide (first-improvement).
        """
        improved_pop  = []
        improved_fits = []
        for ind in population:
            if full:
                new_ind = two_opt(ind, self.dist, max_iter=50)
            else:
                new_ind = two_opt_fast(ind, self.dist, max_no_improve=10)
            cost = tour_length(new_ind, self.dist)
            improved_pop.append(new_ind)
            improved_fits.append(cost)
        return improved_pop, improved_fits

    # ─────────────────────────────────────────────────────────────────────
    def run(self) -> Tuple[Individual, float, History]:
        """
        Exécute l'Algorithme Mémétique.

        Retourne
        --------
        best_tour : meilleure permutation trouvée
        best_cost : longueur de la meilleure tournée
        history   : liste de dicts {gen, best, avg, std} pour la convergence
        """
        import statistics

        # ── Initialisation ──────────────────────────────────────────────
        pop  = self._init_population()
        fits = self._evaluate(pop)

        # Mise à jour de la meilleure solution initiale
        best_idx  = min(range(self.pop_size), key=lambda i: fits[i])
        self.best_tour = list(pop[best_idx])
        self.best_cost = fits[best_idx]

        history: History = []

        if self.verbose:
            print(f"  Initialisation terminée. Meilleur coût initial : {self.best_cost:.2f}")

        # ── Boucle évolutive ────────────────────────────────────────────
        for gen in range(1, self.max_gen + 1):
            new_pop  = []
            new_fits = []

            # Elitisme : transmettre les meilleurs sans modification
            elites, elite_fits = elitism(pop, fits, self.elite_size)
            new_pop.extend(elites)
            new_fits.extend(elite_fits)

            # Générer (pop_size - elite_size) nouveaux individus
            while len(new_pop) < self.pop_size:
                # Sélection des parents
                parent1 = tournament_selection(pop, fits,
                                               k=self.tournament_k,
                                               rng=self.rng)
                parent2 = tournament_selection(pop, fits,
                                               k=self.tournament_k,
                                               rng=self.rng)

                # Croisement OX
                if self.rng.random() < self.crossover_rate:
                    child1, child2 = order_crossover(parent1, parent2,
                                                     rng=self.rng)
                else:
                    child1, child2 = list(parent1), list(parent2)

                # Mutation par inversion
                child1 = inversion_mutation(child1, self.mutation_rate, self.rng)
                child2 = inversion_mutation(child2, self.mutation_rate, self.rng)

                # Recherche locale sur les enfants (2-opt rapide)
                child1 = two_opt_fast(child1, self.dist, max_no_improve=5)
                child2 = two_opt_fast(child2, self.dist, max_no_improve=5)

                new_pop.append(child1)
                if len(new_pop) < self.pop_size:
                    new_pop.append(child2)

            # Évaluer la nouvelle population
            new_fits = self._evaluate(new_pop)

            # Recherche locale globale (toutes les ls_freq générations)
            if gen % self.ls_freq == 0:
                new_pop, new_fits = self._local_search_population(
                    new_pop, new_fits, full=True)

            pop  = new_pop
            fits = new_fits

            # Mettre à jour la meilleure solution globale
            best_idx = min(range(len(pop)), key=lambda i: fits[i])
            if fits[best_idx] < self.best_cost:
                self.best_cost = fits[best_idx]
                self.best_tour = list(pop[best_idx])

            # Historique de convergence
            avg_cost = statistics.mean(fits)
            std_cost = statistics.stdev(fits) if len(fits) > 1 else 0.0
            history.append({
                "gen":  gen,
                "best": self.best_cost,
                "avg":  round(avg_cost, 2),
                "std":  round(std_cost, 2),
            })

            # Affichage périodique
            if self.verbose and (gen % 50 == 0 or gen == 1):
                print(f"  Gén. {gen:4d}/{self.max_gen} | "
                      f"Meilleur={self.best_cost:.2f} | "
                      f"Moy={avg_cost:.2f} | "
                      f"Std={std_cost:.2f}")

        return self.best_tour, self.best_cost, history


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from tsp_parser import generate_random_instance

    print("=== Test Algorithme Mémétique (n=30 villes aléatoires) ===\n")
    coords, name = generate_random_instance(30, seed=123)
    ma = MemeticAlgorithm(
        coords=coords,
        pop_size=50,
        max_gen=200,
        elite_rate=0.1,
        crossover_rate=0.85,
        mutation_rate=0.15,
        tournament_k=5,
        ls_freq=10,
        seed=42,
        verbose=True
    )
    best_tour, best_cost, history = ma.run()
    print(f"\nMeilleure tournée : {best_tour}")
    print(f"Meilleur coût     : {best_cost:.2f}")
    print(f"Générations       : {len(history)}")
