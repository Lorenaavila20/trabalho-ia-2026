"""CLONALG (seleção clonal) para coloração de grafos (implementação própria).

Anticorpo = permutação de prioridade dos vértices; afinidade = -s(x) (transformação monotônica do custo; os
resultados são reportados na escala original f = nº de cores). Clonagem proporcional ao ranking de afinidade;
hipermutação inversamente proporcional à afinidade (nº de movimentos de inserção cresce com o rank); a viabilidade
é preservada porque qualquer permutação decodifica em coloração válida.
"""
import numpy as np
from problem import ColoringProblem, insertion_move


def run_clonalg(problem: ColoringProblem, seed, N=20, beta=0.5, d=3, pmax=0.1):
    rng = np.random.default_rng(seed)
    n = problem.n
    pop, sc = [], []
    for _ in range(N):
        if problem.remaining <= 0:
            break
        g = rng.permutation(n); pop.append(g); sc.append(problem.evaluate(g)[0])
    while problem.remaining > 0:
        order = np.argsort(sc, kind="stable")
        pop = [pop[i] for i in order]; sc = [sc[i] for i in order]
        clones, csc = [], []
        for rank, ab in enumerate(pop):
            n_clones = max(1, int(round(beta * N / (rank + 1))))          # clonagem
            n_mut = 1 + int(n * pmax * rank / max(1, N - 1))              # hipermutação
            for _ in range(n_clones):
                if problem.remaining <= 0:
                    break
                c = ab.copy()
                for _ in range(n_mut):
                    c = insertion_move(c, rng)
                clones.append(c); csc.append(problem.evaluate(c)[0])
        pool, psc = pop + clones, sc + csc                                # seleção dos N melhores (μ+λ)
        order = np.argsort(psc, kind="stable")[:N]
        pop = [pool[i] for i in order]; sc = [psc[i] for i in order]
        for j in range(1, d + 1):                                         # metadinâmica: troca dos d piores
            if problem.remaining <= 0 or len(pop) < j:
                break
            g = rng.permutation(n); pop[-j] = g; sc[-j] = problem.evaluate(g)[0]
    return problem
