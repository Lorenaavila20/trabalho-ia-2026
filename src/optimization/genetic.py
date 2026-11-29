"""Algoritmo Genético (implementação própria). Codificação: permutação de prioridade dos vértices."""
import numpy as np
from problem import ColoringProblem, insertion_move


def order_crossover(p1, p2, rng):
    """OX: copia um segmento de p1 e completa com os genes de p2 na ordem em que aparecem."""
    n = len(p1)
    a, b = sorted(rng.integers(0, n + 1, size=2))
    child = np.full(n, -1)
    child[a:b] = p1[a:b]
    taken = np.zeros(n, dtype=bool); taken[p1[a:b]] = True
    rest = p2[~taken[p2]]
    child[:a] = rest[:a]; child[b:] = rest[a:]
    return child


def run_ga(problem: ColoringProblem, seed, pop_size=50, pc=0.9, pm=0.3, tour=3, elite=2):
    rng = np.random.default_rng(seed)
    n = problem.n
    pop, sc = [], []
    for _ in range(pop_size):
        if problem.remaining <= 0:
            break
        g = rng.permutation(n); pop.append(g); sc.append(problem.evaluate(g)[0])
    while problem.remaining > 0:
        order = np.argsort(sc, kind="stable")
        new_pop = [pop[i].copy() for i in order[:elite]]        # elitismo
        new_sc = [sc[i] for i in order[:elite]]
        sc_arr = np.array(sc)
        while len(new_pop) < pop_size and problem.remaining > 0:
            def pick():                                          # seleção por torneio
                c = rng.integers(0, len(pop), size=tour)
                return pop[c[np.argmin(sc_arr[c])]]
            p1, p2 = pick(), pick()
            child = order_crossover(p1, p2, rng) if rng.random() < pc else p1.copy()
            if rng.random() < pm:                                # mutação por inserção
                child = insertion_move(child, rng)
            new_pop.append(child); new_sc.append(problem.evaluate(child)[0])
        pop, sc = new_pop, new_sc                                # substituição geracional com elitismo
    return problem
