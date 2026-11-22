# Trabalho 2 – Inteligência Artificial (CEFET-MG, Divinópolis) – 2026/2

**Grupo:** Lorena Ávila  
**Parte 1:** base *Pima Indians Diabetes* (UCI / Kaggle) – classificação binária  
**Parte 2:** Problema **7 – "Problema de coloração de grafos minimizando o número de cores sem conflitos"** (lista oficial de 50 problemas)

## Requisitos e instalação
Python 3.10+.
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Execução (tudo a partir da raiz do repositório)
```bash
make all            # ou rode os passos abaixo manualmente
python data/download.py                      # baixa data/raw/diabetes.csv
cd src/supervised && python eda.py && python train_models.py && cd ../..   # Parte 1
python src/optimization/experiment.py        # Parte 2 (≈5 min em 1 CPU)
pytest -q tests                              # testes do avaliador/restrições/algoritmos
python reports/build_report.py               # regenera reports/relatorio.pdf
```
Tabelas em `results/tables/`, figuras em `results/figures/`.

## Parte 1 – dados
- **Nome:** Pima Indians Diabetes Database. **Origem:** UCI Machine Learning Repository / Kaggle (`uciml/pima-indians-diabetes-database`). O script usa um espelho público no GitHub (`jbrownlee/Datasets`) por não exigir login.
- **Autoria:** National Institute of Diabetes and Digestive and Kidney Diseases (Smith et al., 1988); doação ao UCI por V. Sigillito. **Licença/uso:** conferir a licença na página da base antes da entrega (no Kaggle consta como domínio público); a base não contém dados pessoais identificáveis e *não* é redistribuída no repositório (`data/raw/` no `.gitignore` – usar `download.py`).
- **Domínio:** mulheres ≥ 21 anos, ascendência Pima; **768 instâncias, 8 atributos**, alvo `Outcome` (1 = diabetes em até 5 anos). **Tarefa:** classificação binária (65,1 % / 34,9 %).
- **Limitações:** ausentes codificados como 0 (Insulin 48,7 %, SkinThickness 29,6 %), população única, amostra pequena.
- **Protocolo:** split estratificado 80/20 (semente 42) antes de qualquer transformação; imputação (mediana) e padronização dentro de `Pipeline`; `GridSearchCV` com `StratifiedKFold(5)` e F1 macro só no treino; teste usado uma única vez.

## Parte 2 – formulação
- **Variáveis/solução:** cor de cada vértice. **Objetivo:** minimizar nº de cores distintas de uma coloração **válida**.
- **Representação comum:** vetor de "cores preferidas" em [0, Δ+1); decodificação por reparo guloso sequencial → sempre válida; avaliador independente `is_valid_coloring` confere aresta por aresta.
- **Instâncias:** `rand50_p0.20`, `rand100_p0.10`, `rand100_p0.30` (G(n,p), sementes 1–3) e `queen8x8` (χ = 9 conhecido).
- **Orçamento:** 20 000 avaliações por execução (conta inicialização, filhos, clones, partículas); 20 execuções, sementes 1000–1019.
- **Algoritmos (do zero):** `genetic.py` (torneio, cruzamento uniforme, mutação por recoloração, elitismo), `swarm.py` (PSO discreto: arredondamento + reparo), `immune.py` (CLONALG: clonagem por ranking, hipermutação, metadinâmica).
- **Referências:** DSATUR, guloso em ordem aleatória, busca aleatória com o mesmo orçamento.

## Entrega
```bash
git tag v1.0-submissao && git push --tags
```
