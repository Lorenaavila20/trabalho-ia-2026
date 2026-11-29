"""Testes do avaliador, das restrições e dos algoritmos (instâncias pequenas e controladas)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "optimization"))
from problem import ColoringProblem, Graph, petersen, queen, is_valid_coloring, dsatur
from genetic import run_ga
from swarm import run_pso
from immune import run_clonalg


def test_known_feasible_solution_petersen():
    g = petersen()
    col = dsatur(g)                                      # solução sabidamente viável (construtiva)
    assert is_valid_coloring(g, col)
    order = np.argsort(col, kind="stable")               # vértices agrupados por classe de cor
    p = ColoringProblem(g, 10)
    score, f = p.evaluate(order)
    assert f <= len(set(col.tolist()))                   # guloso nessa ordem não usa mais cores que a solução dada
    assert is_valid_coloring(g, p.decode(order))


def test_invalid_solution_detected_by_independent_checker():
    g = petersen()
    bad = np.zeros(g.n, dtype=np.int64)                  # todos na mesma cor: viola restrições
    assert not is_valid_coloring(g, bad)
    # qualquer ordem decodificada é válida e o objetivo corresponde à solução decodificada
    rng = np.random.default_rng(0)
    p = ColoringProblem(g, 50)
    for _ in range(20):
        order = rng.permutation(g.n)
        _, f = p.evaluate(order)
        col = p.decode(order)
        assert is_valid_coloring(g, col) and f == len(set(col.tolist()))


def test_small_controlled_instance_triangle():
    g = Graph(3, [(0, 1), (1, 2), (0, 2)], "triangulo")  # χ = 3
    p = ColoringProblem(g, 500)
    run_ga(p, seed=0)
    assert p.best_f == 3 and is_valid_coloring(g, p.best_colors)


def test_algorithms_valid_budget_and_reproducible():
    g = queen(5, 5)
    for fn in (run_ga, run_pso, run_clonalg):
        res = []
        for _ in range(2):
            p = ColoringProblem(g, 1500); fn(p, seed=123)
            assert p.evals == 1500                          # orçamento respeitado exatamente
            assert is_valid_coloring(g, p.best_colors)
            res.append((p.best_f, tuple(p.trace[-5:])))
        assert res[0] == res[1]                              # mesma semente -> mesmo resultado


def test_queen8x8_properties():
    g = queen(8, 8)
    assert g.n == 64 and g.m == 728
    # número cromático conhecido é 9: nenhum método pode retornar solução válida com < 9 cores
    p = ColoringProblem(g, 3000); run_clonalg(p, seed=1)
    assert p.best_f >= 9
