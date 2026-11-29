"""Problema 7 da lista oficial: Problema de coloração de grafos (minimizar cores, coloração válida).

Interface comum (Apêndice B): decode(ordem) -> coloração; evaluate(ordem) -> (score, f).
Candidato = ORDEM DE PRIORIDADE dos vértices (permutação). Os métodos usam representações internas próprias
(AG/CLONALG: permutação; PSO: chaves aleatórias reais -> argsort), todas convertidas inequivocamente em permutação.
Decodificação: coloração gulosa first-fit na ordem dada (cada vértice recebe a menor cor livre entre vizinhos já
coloridos) -> a coloração decodificada é SEMPRE válida; o avaliador independente is_valid_coloring confere aresta por aresta.
Objetivo original f(x) = número de cores da coloração decodificada (minimização).
Critério de seleção comum aos 3 métodos: s(x) = f(x) + |última classe de cor|/(n+1)  (desempate < 1, não altera f);
f e viabilidade são sempre reportados separadamente.
"""
from __future__ import annotations
import numpy as np


class Graph:
    def __init__(self, n, edges, name="grafo"):
        self.n, self.name = n, name
        es = sorted({(min(u, v), max(u, v)) for u, v in edges if u != v})
        self.edges, self.m = es, len(es)
        self.eu = np.array([e[0] for e in es], dtype=np.int64)
        self.ev = np.array([e[1] for e in es], dtype=np.int64)
        self.adj = [[] for _ in range(n)]
        for u, v in es:
            self.adj[u].append(v); self.adj[v].append(u)
        self.lower = [[u for u in a if u < v] for v, a in enumerate(self.adj)]
        self.max_deg = max(len(a) for a in self.adj)


def gnp(n, p, seed, name=None):
    rng = np.random.default_rng(seed)
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
    return Graph(n, edges, name or f"rand{n}_p{p:.2f}")


def queen(rows, cols):
    """Grafo da rainha (queen r x c). queen8x8 tem número cromático conhecido = 9."""
    idx = lambda i, j: i * cols + j
    edges = []
    for i in range(rows):
        for j in range(cols):
            for k in range(rows):
                for l in range(cols):
                    if (i, j) < (k, l) and (i == k or j == l or abs(i - k) == abs(j - l)):
                        edges.append((idx(i, j), idx(k, l)))
    return Graph(rows * cols, edges, f"queen{rows}x{cols}")


def petersen():
    edges = [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] \
            + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
    return Graph(10, edges, "petersen")  # número cromático = 3


def is_valid_coloring(g: Graph, colors) -> bool:
    """Avaliador independente: verifica aresta por aresta, sem usar o reparo."""
    return all(colors[u] != colors[v] for u, v in g.edges)


def greedy_by_order(g: Graph, order) -> np.ndarray:
    """Decodificador: first-fit na ordem de prioridade dada. Sempre produz coloração válida."""
    col = [-1] * g.n
    adj = g.adj
    for v in (order.tolist() if hasattr(order, "tolist") else order):
        used = {col[u] for u in adj[v]}
        c = 0
        while c in used:
            c += 1
        col[v] = c
    return np.array(col, dtype=np.int64)


def dsatur(g: Graph) -> np.ndarray:
    """Referência construtiva clássica (DSATUR)."""
    col = [-1] * g.n
    sat = [set() for _ in range(g.n)]
    for _ in range(g.n):
        v = max((u for u in range(g.n) if col[u] < 0), key=lambda u: (len(sat[u]), len(g.adj[u])))
        c = 0
        while c in sat[v]:
            c += 1
        col[v] = c
        for u in g.adj[v]:
            sat[u].add(c)
    return np.array(col)


def random_greedy(g: Graph, rng) -> np.ndarray:
    """Referência: guloso first-fit em ordem aleatória (uma amostra)."""
    return greedy_by_order(g, rng.permutation(g.n))


def insertion_move(perm, rng):
    """Remove um vértice e o reinsere em outra posição (usado na mutação do AG e na hipermutação do CLONALG)."""
    n = len(perm)
    i, j = rng.integers(0, n, size=2)
    v = perm[i]
    perm = np.delete(perm, i)
    return np.insert(perm, j, v)


class ColoringProblem:
    """Avaliador único com orçamento de avaliações; conta TODA chamada (inicialização, filhos, clones, partículas)."""

    def __init__(self, graph: Graph, budget: int):
        self.g, self.budget, self.n = graph, budget, graph.n
        self.evals = 0
        self.best_f, self.best_colors = np.inf, None
        self.trace = []  # melhor f viável até a avaliação i (curva de convergência por avaliações)

    @property
    def remaining(self):
        return self.budget - self.evals

    def decode(self, order):
        return greedy_by_order(self.g, order)

    def evaluate(self, order):
        col = greedy_by_order(self.g, order)
        f = int(col.max()) + 1
        last = int(np.count_nonzero(col == f - 1))
        self.evals += 1
        if f < self.best_f:
            self.best_f, self.best_colors = f, col
        self.trace.append(self.best_f)
        return f + last / (self.n + 1), f
