"""PSO adaptado a um problema de permutação por chaves aleatórias (implementação própria).

Posição x_i in [0,1]^n (uma chave real por vértice) e velocidade v_i; atualização padrão com termo inercial,
cognitivo (pbest) e social (gbest). Decodificação posição -> decisão válida:
  1) ordem de prioridade = argsort(x_i)  (chaves menores = vértices coloridos primeiro);
  2) coloração gulosa first-fit nessa ordem (problem.decode) -> coloração SEMPRE válida.
O mapeamento é determinístico (empates de chave resolvidos pelo índice do vértice).
"""
import numpy as np
from problem import ColoringProblem


def run_pso(problem: ColoringProblem, seed, swarm=30, w_max=0.9, w_min=0.4, c1=1.5, c2=1.5, vmax=0.25):
    rng = np.random.default_rng(seed)
    n = problem.n
    decode = lambda x: np.argsort(x, kind="stable")
    X = rng.random((min(swarm, problem.remaining), n))
    V = rng.uniform(-vmax, vmax, size=X.shape)
    pbest, pb_sc = X.copy(), np.array([problem.evaluate(decode(x))[0] for x in X])
    gi = int(np.argmin(pb_sc)); gbest, gb_sc = pbest[gi].copy(), pb_sc[gi]
    total_iters = max(1, problem.budget // swarm)
    it = 0
    while problem.remaining > 0:
        w = w_max - (w_max - w_min) * min(1.0, it / total_iters)
        for i in range(len(X)):
            if problem.remaining <= 0:
                break
            r1, r2 = rng.random(n), rng.random(n)
            V[i] = np.clip(w * V[i] + c1 * r1 * (pbest[i] - X[i]) + c2 * r2 * (gbest - X[i]), -vmax, vmax)
            X[i] = np.clip(X[i] + V[i], 0.0, 1.0)
            s = problem.evaluate(decode(X[i]))[0]
            if s < pb_sc[i]:
                pbest[i], pb_sc[i] = X[i].copy(), s
                if s < gb_sc:
                    gbest, gb_sc = X[i].copy(), s
        it += 1
    return problem
