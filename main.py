#!/usr/bin/env python3
"""
=============================================================================
  Algorithme Mémétique pour le Problème du Voyageur de Commerce (TSP)
=============================================================================
  Auteurs   : Équipe MARPOC – Master I Recherche Opérationnelle, USTHB
  Méthode   : Algorithme Génétique (GA) + Recherche Locale 2-opt
  Année     : 2025-2026
=============================================================================
  Structure des modules :
    - tsp_parser.py      : Lecture des fichiers .tsp (format TSPLIB)
    - local_search.py    : Recherche locale (2-opt, 3-opt)
    - genetic_operators.py: Sélection, Croisement (OX), Mutation
    - memetic.py         : Algorithme Mémétique principal
    - main.py            : Point d'entrée, batch runner, sauvegarde CSV
=============================================================================
"""

import os
import csv
import time
import argparse
import json
from memetic import MemeticAlgorithm
from tsp_parser import read_tsp, generate_random_instance


# ─────────────────────────────────────────────────────────────────────────────
# Valeurs optimales connues (BKS / Opt) pour les instances TSPLIB classiques
# ─────────────────────────────────────────────────────────────────────────────
KNOWN_OPTIMAL = {
    "berlin52": 7542,
    "eil51":    426,
    "eil76":    538,
    "ch130":    6110,
    "ch150":    6528,
    "kroA100":  21282,
    "kroB100":  22141,
    "rat99":    1211,
    "lin105":   14379,
    "pr76":     108159,
}


def compute_er(best_found: float, optimal: float) -> float:
    """Écart Relatif à l'Optimum (%) = (best_found - optimal) / optimal * 100"""
    return (best_found - optimal) / optimal * 100.0


def run_single(instance_path: str,
               pop_size: int = 80,
               max_gen: int = 500,
               elite_rate: float = 0.1,
               crossover_rate: float = 0.85,
               mutation_rate: float = 0.15,
               tournament_k: int = 5,
               ls_freq: int = 10,
               seed: int = 42,
               verbose: bool = True):
    """
    Lance l'Algorithme Mémétique sur une instance TSP.

    Paramètres
    ----------
    instance_path  : chemin vers le fichier .tsp (TSPLIB) ou nom d'instance
    pop_size       : taille de la population
    max_gen        : nombre maximal de générations
    elite_rate     : fraction d'élites conservées (elitisme)
    crossover_rate : probabilité de croisement OX
    mutation_rate  : probabilité de mutation par inversion
    tournament_k   : taille du tournoi de sélection
    ls_freq        : fréquence d'application de la recherche locale (toutes les N gén.)
    seed           : graine aléatoire pour reproductibilité
    verbose        : afficher la progression

    Retourne
    -------
    dict avec les résultats de l'exécution
    """
    # Lecture des coordonnées
    if os.path.isfile(instance_path):
        coords, name = read_tsp(instance_path)
    else:
        # Génération aléatoire si le fichier n'existe pas
        n = 51
        coords, name = generate_random_instance(n, seed=seed)
        print(f"  [INFO] Fichier non trouvé. Instance aléatoire générée (n={n}).")

    n = len(coords)
    if verbose:
        print(f"\n{'='*60}")
        print(f"  Instance : {name}   |   n = {n} villes")
        print(f"{'='*60}")

    ma = MemeticAlgorithm(
        coords=coords,
        pop_size=pop_size,
        max_gen=max_gen,
        elite_rate=elite_rate,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        tournament_k=tournament_k,
        ls_freq=ls_freq,
        seed=seed,
        verbose=verbose
    )

    t0 = time.perf_counter()
    best_tour, best_cost, history = ma.run()
    cpu_time = time.perf_counter() - t0

    opt = KNOWN_OPTIMAL.get(name, None)
    er = compute_er(best_cost, opt) if opt else None

    if verbose:
        print(f"\n  ✔ Meilleure distance trouvée : {best_cost:.2f}")
        if opt:
            print(f"  ✔ Optimum connu (BKS)        : {opt}")
            print(f"  ✔ Écart Relatif (ER)          : {er:.2f} %")
        print(f"  ✔ Temps CPU                   : {cpu_time:.3f} s")

    return {
        "instance": name,
        "n": n,
        "best_cost": round(best_cost, 2),
        "optimal": opt,
        "er_percent": round(er, 4) if er is not None else "N/A",
        "cpu_time_s": round(cpu_time, 4),
        "best_tour": best_tour,
        "history": history,
        "pop_size": pop_size,
        "max_gen": max_gen,
        "seed": seed,
    }


def batch_run(instances: list,
              n_runs: int = 30,
              output_csv: str = "results.csv",
              output_json: str = "results_detail.json",
              **kwargs):
    """
    Exécute l'algorithme sur plusieurs instances et plusieurs runs.
    Sauvegarde les résultats en CSV et JSON.
    """
    all_results = []
    csv_rows = []

    for inst_path in instances:
        inst_results = []
        print(f"\n{'#'*60}")
        print(f"  Batch : {os.path.basename(inst_path)}  ({n_runs} runs)")
        print(f"{'#'*60}")

        costs = []
        times = []
        for run_id in range(n_runs):
            seed = 42 + run_id
            res = run_single(inst_path, seed=seed, verbose=(run_id == 0), **kwargs)
            costs.append(res["best_cost"])
            times.append(res["cpu_time_s"])
            inst_results.append(res)
            print(f"  Run {run_id+1:02d}/{n_runs} | Coût={res['best_cost']:.2f} | ER={res['er_percent']}% | t={res['cpu_time_s']:.3f}s")

        import statistics
        best_c  = min(costs)
        avg_c   = statistics.mean(costs)
        std_c   = statistics.stdev(costs) if len(costs) > 1 else 0.0
        avg_t   = statistics.mean(times)
        opt     = inst_results[0]["optimal"]
        er_best = compute_er(best_c, opt) if opt else "N/A"
        er_avg  = compute_er(avg_c, opt) if opt else "N/A"

        print(f"\n  ─── Résumé {inst_results[0]['instance']} ───")
        print(f"  Meilleur coût  : {best_c:.2f}  |  Optimal: {opt}")
        print(f"  Coût moyen     : {avg_c:.2f}  ±  {std_c:.2f}")
        print(f"  ER (best)      : {round(er_best,3) if isinstance(er_best, float) else er_best} %")
        print(f"  ER (avg)       : {round(er_avg,3) if isinstance(er_avg, float) else er_avg} %")
        print(f"  Temps moy CPU  : {avg_t:.3f} s")

        csv_rows.append({
            "instance":      inst_results[0]["instance"],
            "n":             inst_results[0]["n"],
            "optimal_BKS":   opt if opt else "?",
            "best_found":    round(best_c, 2),
            "avg_cost":      round(avg_c, 2),
            "std_cost":      round(std_c, 2),
            "er_best_%":     round(er_best, 4) if isinstance(er_best, float) else "N/A",
            "er_avg_%":      round(er_avg, 4) if isinstance(er_avg, float) else "N/A",
            "avg_cpu_s":     round(avg_t, 4),
            "n_runs":        n_runs,
        })
        all_results.extend(inst_results)

    # Sauvegarde CSV
    if csv_rows:
        fieldnames = list(csv_rows[0].keys())
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"\n  ✔ Résultats CSV sauvegardés : {output_csv}")

    # Sauvegarde JSON (détails complets, sans le tour pour alléger)
    for r in all_results:
        r.pop("best_tour", None)   # trop lourd en JSON
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"  ✔ Résultats JSON sauvegardés : {output_json}")

    return csv_rows, all_results


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Algorithme Mémétique pour TSP – MARPOC M1 RO 2026"
    )
    parser.add_argument("--instances", nargs="+",
                        default=["berlin52.tsp", "eil51.tsp", "ch130.tsp"],
                        help="Chemins vers les fichiers .tsp")
    parser.add_argument("--pop_size",  type=int,   default=80)
    parser.add_argument("--max_gen",   type=int,   default=500)
    parser.add_argument("--n_runs",    type=int,   default=30)
    parser.add_argument("--ls_freq",   type=int,   default=10,
                        help="Appliquer 2-opt toutes les N générations")
    parser.add_argument("--output_csv", default="results.csv")
    args = parser.parse_args()

    batch_run(
        instances=args.instances,
        n_runs=args.n_runs,
        output_csv=args.output_csv,
        pop_size=args.pop_size,
        max_gen=args.max_gen,
        ls_freq=args.ls_freq,
    )
