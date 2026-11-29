"""Experimentos da Parte 2: AG x PSO x CLONALG (+ referências) no Problema 7 (coloração de grafos).

Uso:  python src/optimization/experiment.py            (orçamento e nº de execuções padrão do relatório)
"""
import json, platform, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from problem import ColoringProblem, gnp, queen, is_valid_coloring, dsatur, random_greedy
from genetic import run_ga
from swarm import run_pso
from immune import run_clonalg

ROOT = Path(__file__).resolve().parents[2]
TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

BUDGET = 20000                 # avaliações da função objetivo por execução (igual para todos os métodos)
N_RUNS = 20                    # execuções independentes por método e instância
SEEDS = [1000 + i for i in range(N_RUNS)]


def run_random_search(problem, seed):
    rng = np.random.default_rng(seed)
    while problem.remaining > 0:
        problem.evaluate(rng.permutation(problem.n))
    return problem


METHODS = {"AG": run_ga, "PSO": run_pso, "CLONALG": run_clonalg, "Busca aleatória": run_random_search}
INSTANCES = {  # definidas ANTES da análise dos resultados
    "rand50_p0.20": lambda: gnp(50, 0.20, seed=1),
    "rand100_p0.10": lambda: gnp(100, 0.10, seed=2),
    "rand100_p0.30": lambda: gnp(100, 0.30, seed=3),
    "queen8x8": lambda: queen(8, 8),          # número cromático conhecido: 9
}


def main():
    rows, traces = [], {}
    for iname, mk in INSTANCES.items():
        g = mk()
        for mname, fn in METHODS.items():
            for seed in SEEDS:
                p = ColoringProblem(g, BUDGET)
                t0 = time.perf_counter(); fn(p, seed); dt = time.perf_counter() - t0
                assert p.evals == BUDGET
                rows.append({"instancia": iname, "metodo": mname, "semente": seed, "melhor_f": int(p.best_f),
                             "viavel": bool(is_valid_coloring(g, p.best_colors)),
                             "tempo_s": dt, "avaliacoes": p.evals})
                traces[(iname, mname, seed)] = np.array(p.trace)
            print(iname, mname, "ok", flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(TAB / "otimizacao_execucoes.csv", index=False)

    def agg(d):
        q1, q3 = d.melhor_f.quantile(.25), d.melhor_f.quantile(.75)
        return pd.Series({"melhor": d.melhor_f.min(), "media": d.melhor_f.mean(), "desvio": d.melhor_f.std(ddof=1),
                          "mediana": d.melhor_f.median(), "IQR": q3 - q1,
                          "viaveis_%": 100 * d.viavel.mean(),
                          "tempo_medio_s": d.tempo_s.mean(), "avaliacoes": d.avaliacoes.iloc[0]})
    summ = runs.groupby(["instancia", "metodo"]).apply(agg, include_groups=False).reset_index()
    summ["instancia"] = pd.Categorical(summ["instancia"], list(INSTANCES)); summ = summ.sort_values(["instancia", "media"])
    summ.round(3).to_csv(TAB / "otimizacao_resumo.csv", index=False)
    print(summ.round(2).to_string())

    # Referências simples
    ref = []
    rng = np.random.default_rng(7)
    for iname, mk in INSTANCES.items():
        g = mk()
        d = dsatur(g); assert is_valid_coloring(g, d)
        rg = [len(set(random_greedy(g, rng).tolist())) for _ in range(100)]
        ref.append({"instancia": iname, "n_vertices": g.n, "n_arestas": g.m, "grau_max": g.max_deg,
                    "DSATUR": len(set(d.tolist())), "guloso_aleatorio_media(100)": np.mean(rg),
                    "guloso_aleatorio_melhor(100)": min(rg),
                    "cromatico_conhecido": 9 if iname == "queen8x8" else ""})
    pd.DataFrame(ref).round(2).to_csv(TAB / "otimizacao_referencias.csv", index=False)
    print(pd.DataFrame(ref).round(2).to_string())

    # Teste estatístico simples (Wilcoxon pareado pelas sementes) entre métodos
    try:
        from scipy.stats import wilcoxon
        st = []
        for iname in INSTANCES:
            piv = runs[runs.instancia == iname].pivot(index="semente", columns="metodo", values="melhor_f")
            for a, b in [("AG", "PSO"), ("AG", "CLONALG"), ("PSO", "CLONALG")]:
                diff = piv[a] - piv[b]
                p = 1.0 if (diff == 0).all() else wilcoxon(piv[a], piv[b]).pvalue
                st.append({"instancia": iname, "comparacao": f"{a} vs {b}", "p_wilcoxon": round(float(p), 4)})
        pd.DataFrame(st).to_csv(TAB / "otimizacao_wilcoxon.csv", index=False)
    except ImportError:
        pass

    # Curvas de convergência (mediana e IQR por nº de avaliações)
    colors = {"AG": "#4C72B0", "PSO": "#55A868", "CLONALG": "#C44E52", "Busca aleatória": "#8C8C8C"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, iname in zip(axes.ravel(), INSTANCES):
        for m in METHODS:
            T = np.array([traces[(iname, m, s)] for s in SEEDS])
            x = np.arange(1, BUDGET + 1)
            ax.plot(x, np.median(T, 0), label=m, color=colors[m])
            ax.fill_between(x, np.percentile(T, 25, 0), np.percentile(T, 75, 0), color=colors[m], alpha=0.15)
        lo = min(np.min([traces[(iname, m, s)][-1] for m in METHODS for s in SEEDS]), 100)
        ax.set_title(iname); ax.set_xlabel("Avaliações da função objetivo"); ax.set_ylabel("Melhor nº de cores (mediana)")
        ax.set_xscale("log"); ax.set_ylim(lo - 1, np.median([traces[(iname, 'Busca aleatória', s)][0] for s in SEEDS]) + 1)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Convergência (mediana e IQR de {N_RUNS} execuções, orçamento = {BUDGET} avaliações)")
    fig.tight_layout(); fig.savefig(FIG / "otimizacao_convergencia.png", dpi=150); plt.close(fig)

    # Boxplot final
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, iname in zip(axes, INSTANCES):
        data = [runs[(runs.instancia == iname) & (runs.metodo == m)].melhor_f for m in METHODS]
        ax.boxplot(data, tick_labels=list(METHODS), patch_artist=True)
        ax.set_title(iname); ax.set_ylabel("Cores usadas (final)"); ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    fig.suptitle("Distribuição do resultado final por método"); fig.tight_layout()
    fig.savefig(FIG / "otimizacao_boxplot.png", dpi=150); plt.close(fig)

    env = {"python": platform.python_version(), "plataforma": platform.platform(), "processador": platform.processor(),
           "orcamento_avaliacoes": BUDGET, "execucoes": N_RUNS, "sementes": SEEDS}
    json.dump(env, open(TAB / "ambiente.json", "w"), indent=2)


if __name__ == "__main__":
    main()
