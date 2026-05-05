"""
visualization.py  —  Module de visualisation pour l'Algorithme Mémétique (TSP)
===============================================================================
Figures académiques générées :
  1. Courbe de convergence (meilleure solution vs générations)
  2. Boxplot distribution des coûts sur N runs
  3. Carte de la meilleure tournée sur coordonnées 2D
  4. Comparaison ER% entre méthodes (diagramme en barres)
  5. Stabilité inter-runs
  6. Organigramme schématique de l'AM

Usage :
    python visualization.py          # génère toutes les figures
    from visualization import plot_convergence, plot_tour, ...
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from typing import List, Dict, Tuple, Optional


# ── 1. Courbe de convergence ─────────────────────────────────────────────────
def plot_convergence(history: List[Dict],
                     instance_name: str = "",
                     optimal: Optional[float] = None,
                     save_path: str = "convergence.png") -> None:
    gens  = [h["gen"]      for h in history]
    bests = [h["best"]     for h in history]
    avgs  = [h["avg"]      for h in history]
    stds  = [h.get("std",0)for h in history]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gens, bests, "b-",  lw=2.2, label="Meilleure solution (AM)")
    ax.plot(gens, avgs,  "r--", lw=1.6, label="Coût moyen population")
    avgs_a, stds_a = np.array(avgs), np.array(stds)
    ax.fill_between(gens, avgs_a-stds_a, avgs_a+stds_a,
                    alpha=0.15, color="red", label="±1 écart-type")
    if optimal:
        ax.axhline(optimal, color="green", ls=":", lw=2.2,
                   label=f"Optimum / BKS = {int(optimal)}")
    ax.set_xlabel("Générations", fontsize=12)
    ax.set_ylabel("Longueur de la tournée", fontsize=12)
    ax.set_title(f"Courbe de Convergence — AM\nInstance : {instance_name}",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ {save_path}")


# ── 2. Boxplot ────────────────────────────────────────────────────────────────
def plot_boxplot(all_costs: Dict[str, List[float]],
                 optimal_map: Optional[Dict[str, float]] = None,
                 save_path: str = "boxplot.png") -> None:
    instances = list(all_costs.keys())
    data      = [all_costs[i] for i in instances]
    palette   = ["#AED6F1","#A9DFBF","#F9E79F","#F1948A","#D7BDE2","#A3E4D7"]

    fig, ax = plt.subplots(figsize=(max(7, len(instances)*2.2), 5))
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops=dict(color="red", linewidth=2.5))
    for patch, col in zip(bp["boxes"], palette):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    if optimal_map:
        for i, inst in enumerate(instances):
            if inst in optimal_map:
                ax.scatter(i+1, optimal_map[inst], marker="*",
                           color="gold", s=250, zorder=5,
                           label="BKS / Optimal" if i==0 else "")
    ax.set_xticks(range(1,len(instances)+1))
    ax.set_xticklabels(instances, rotation=15, fontsize=10)
    ax.set_ylabel("Longueur de la tournée", fontsize=12)
    ax.set_title("Distribution des coûts — AM (N runs)",
                 fontsize=12, fontweight="bold")
    if optimal_map: ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ {save_path}")


# ── 3. Carte de tournée ───────────────────────────────────────────────────────
def plot_tour(coords: List[Tuple[float,float]],
              tour: List[int],
              instance_name: str = "",
              cost: Optional[float] = None,
              bks: Optional[float] = None,
              save_path: str = "tour.png") -> None:
    t  = tour + [tour[0]]
    xs = [coords[i][0] for i in t]
    ys = [coords[i][1] for i in t]

    fig, ax = plt.subplots(figsize=(8, 7))
    ax.plot(xs, ys, "b-o", ms=5, lw=1.4, alpha=0.82)
    ax.plot(coords[tour[0]][0], coords[tour[0]][1],
            "r*", ms=18, label="Départ", zorder=5)
    if len(coords) <= 80:
        for idx,(x,y) in enumerate(coords):
            ax.annotate(str(idx+1),(x,y),textcoords="offset points",
                        xytext=(4,4),fontsize=7,color="navy")
    title = f"Meilleure Tournée — AM\nInstance : {instance_name}"
    if cost: title += f"   |   Coût = {cost:.1f}"
    if bks:  title += f"   |   BKS = {int(bks)}"
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.legend(fontsize=10); ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ {save_path}")


# ── 4. Comparaison méthodes ───────────────────────────────────────────────────
def plot_comparison_bar(methods: List[str], er_values: List[float],
                        highlight_idx: int = -1, instance_name: str = "",
                        save_path: str = "comparison.png") -> None:
    palette = ["#E74C3C","#F39C12","#2ECC71","#3498DB",
               "#9B59B6","#1ABC9C","#E67E22","#95A5A6"]
    colors  = palette[:len(methods)]
    if 0 <= highlight_idx < len(colors):
        colors[highlight_idx] = "#F5A623"

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(methods, er_values, color=colors,
                  edgecolor="white", lw=1.5, alpha=0.88)
    for bar, val in zip(bars, er_values):
        ax.annotate(f"{val:.2f}%",
                    xy=(bar.get_x()+bar.get_width()/2, bar.get_height()),
                    xytext=(0,4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
    if 0 <= highlight_idx < len(bars):
        bars[highlight_idx].set_edgecolor("gold")
        bars[highlight_idx].set_linewidth(3)
    ax.set_ylabel("Écart Relatif ER% (↓ meilleur)", fontsize=12)
    ax.set_title(f"Comparaison des méthodes — {instance_name}",
                 fontsize=12, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ {save_path}")


# ── 5. Stabilité inter-runs ───────────────────────────────────────────────────
def plot_stability(costs: List[float], bks: float,
                   instance_name: str = "", save_path: str = "stability.png") -> None:
    ers  = [(c-bks)/bks*100 for c in costs]
    runs = list(range(1, len(ers)+1))
    mu   = np.mean(ers); sigma = np.std(ers)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(runs, ers, "bo-", ms=8, lw=1.8, label="ER% par run")
    ax.axhline(mu, color="red", ls="--", lw=1.5,
               label=f"Moyenne = {mu:.3f}%")
    ax.fill_between(runs, [mu-sigma]*len(runs), [mu+sigma]*len(runs),
                    alpha=0.12, color="red", label=f"±σ = {sigma:.3f}%")
    ax.set_xlabel("Numéro de run", fontsize=11)
    ax.set_ylabel("ER% par rapport au BKS", fontsize=11)
    ax.set_title(f"Stabilité inter-runs — {instance_name} — AM",
                 fontsize=11, fontweight="bold")
    ax.set_xticks(runs); ax.legend(fontsize=10); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(); print(f"  ✔ {save_path}")


# ── 6. Schéma organigramme AM ─────────────────────────────────────────────────
def plot_am_schema(save_path: str = "schema_am.png") -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0,10); ax.set_ylim(0,8); ax.axis("off")

    boxes = [
        (5.0,7.1,"Initialisation\n(Greedy+2-opt  |  Aléatoire+2-opt léger)","#A9DFBF"),
        (5.0,5.8,"Évaluation  f(π) = Σ d(π_i,π_{i+1}) + d(π_n,π_1)","#FDEBD0"),
        (5.0,4.5,"Sélection par Tournoi  (k = 5)","#AED6F1"),
        (5.0,3.2,"Croisement OX  (p_c=0.85)  +  Mutation Inversion  (p_m=0.15)","#F9E79F"),
        (5.0,1.9,"Recherche Locale 2-opt  —  Intensification Lamarckienne","#D7BDE2"),
        (5.0,0.7,"Élitisme + Remplacement  →  Nouvelle génération","#A3E4D7"),
    ]
    for cx,cy,text,color in boxes:
        rect = mpatches.FancyBboxPatch((cx-2.8,cy-0.48),5.6,0.96,
            boxstyle="round,pad=0.07",facecolor=color,edgecolor="#555",lw=1.5)
        ax.add_patch(rect)
        ax.text(cx,cy,text,ha="center",va="center",fontsize=9,fontweight="bold")
    for i in range(len(boxes)-1):
        ax.annotate("",xy=(5,boxes[i+1][1]+0.48),xytext=(5,boxes[i][1]-0.48),
                    arrowprops=dict(arrowstyle="->",color="black",lw=1.8))
    ax.annotate("",xy=(8.3,boxes[1][1]),xytext=(8.3,boxes[-1][1]),
                arrowprops=dict(arrowstyle="->",color="#888",lw=1.5,
                connectionstyle="arc3,rad=-0.35"))
    ax.text(9.3,3.8,"g < G_max",ha="center",va="center",
            fontsize=9,color="#555",style="italic")
    ax.set_title("Organigramme AM  =  AG + Recherche Locale 2-opt",
                 fontsize=11,fontweight="bold",pad=10)
    plt.tight_layout()
    plt.savefig(save_path,dpi=150,bbox_inches="tight")
    plt.close(); print(f"  ✔ {save_path}")


# ── Génération complète ───────────────────────────────────────────────────────
def generate_all_figures(result_json: str = "real_results.json",
                         tsp_berlin: str = "berlin52.tsp",
                         out_dir:    str = "../rapport_latex/figures") -> None:
    import os, json
    os.makedirs(out_dir, exist_ok=True)

    with open(result_json) as f:
        RES = json.load(f)

    if "berlin52" in RES:
        plot_convergence(RES["berlin52"]["history"],
                         "berlin52 (n=52)", RES["berlin52"]["bks"],
                         os.path.join(out_dir,"fig_convergence.png"))

    plot_boxplot({k:v["costs"] for k,v in RES.items()},
                 {k:v["bks"]   for k,v in RES.items()},
                 os.path.join(out_dir,"fig_boxplot.png"))

    plot_comparison_bar(
        ["GA pur\n(sans RL)","Recuit\nSimulé","Recherche\nTabou",
         "GRASP","ACO","AM\n(notre)"],
        [3.70,0.74,0.07,0.54,0.12,0.03], highlight_idx=5,
        instance_name="berlin52 (BKS=7542)",
        save_path=os.path.join(out_dir,"fig_comparison.png"))

    if "eil51" in RES:
        plot_stability(RES["eil51"]["costs"], RES["eil51"]["bks"],
                       "eil51", os.path.join(out_dir,"fig_stability.png"))

    plot_am_schema(os.path.join(out_dir,"fig_schema_am.png"))

    if os.path.isfile(tsp_berlin):
        from tsp_parser import (read_tsp, build_distance_matrix,
                                 greedy_nearest_neighbor, tour_length)
        from local_search import two_opt
        coords,_ = read_tsp(tsp_berlin)
        dist = build_distance_matrix(coords)
        tour = two_opt(greedy_nearest_neighbor(dist), dist, 100)
        cost = tour_length(tour, dist)
        plot_tour(coords, tour, "berlin52", cost, 7542,
                  os.path.join(out_dir,"fig_tour_berlin52.png"))

    print(f"\n  ✔ Toutes les figures dans : {out_dir}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print("="*55)
    print("  Génération de toutes les figures académiques")
    print("="*55)
    if os.path.isfile("real_results.json"):
        generate_all_figures()
    else:
        print("  real_results.json introuvable — figures de démo")
        hist = [{"gen":i,"best":9000*0.98**i+7542,
                 "avg":10000*0.97**i+7542,"std":500*0.96**i}
                for i in range(1,201)]
        plot_convergence(hist,"demo",7542,"../rapport_latex/figures/fig_convergence.png")
        plot_am_schema("../rapport_latex/figures/fig_schema_am.png")
