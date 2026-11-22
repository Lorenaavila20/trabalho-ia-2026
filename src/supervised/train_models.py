"""Treino e comparação dos 5 modelos obrigatórios (+ ablação sem escalonamento p/ KNN e SVM)."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from preprocess import ROOT, SEED, load_clean, split, cv_splitter, make_pipeline
from evaluate import CV_SCORING, test_metrics

TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

Xtr, Xte, ytr, yte = split(load_clean())
cv = cv_splitter()

# nome -> (estimador, escalar?, grade de hiperparâmetros, é_ablação)
MODELS = {
    "Árvore de Decisão": (DecisionTreeClassifier(random_state=SEED), False, {
        "clf__criterion": ["gini", "entropy"], "clf__max_depth": [2, 3, 4, 5, 7, None],
        "clf__min_samples_leaf": [1, 5, 10, 20]}, False),
    "KNN": (KNeighborsClassifier(), True, {
        "clf__n_neighbors": [3, 5, 7, 11, 15, 21], "clf__weights": ["uniform", "distance"]}, False),
    "SVM": (SVC(), True, {
        "clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10, 100]}, False),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1), False, {
        "clf__n_estimators": [100, 300, 500], "clf__max_depth": [3, 5, 8, None],
        "clf__min_samples_leaf": [1, 3, 5]}, False),
    "AdaBoost": (AdaBoostClassifier(random_state=SEED), False, {
        "clf__n_estimators": [50, 100, 200, 400], "clf__learning_rate": [0.01, 0.1, 0.5, 1.0]}, False),
    "KNN (sem escala)": (KNeighborsClassifier(), False, {
        "clf__n_neighbors": [3, 5, 7, 11, 15, 21], "clf__weights": ["uniform", "distance"]}, True),
    "SVM (sem escala)": (SVC(max_iter=200000), False, {
        "clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10]}, True),
}

cv_rows, test_rows, params_rows, best = [], [], [], {}
for name, (est, scale, grid, ablation) in MODELS.items():
    print("Ajustando", name, flush=True)
    gs = GridSearchCV(make_pipeline(est, scale), grid, scoring="f1_macro", cv=cv,
                      refit=True, n_jobs=1)
    gs.fit(Xtr, ytr)  # seleção de hiperparâmetros SOMENTE com treino
    model = gs.best_estimator_
    best[name] = model
    res = cross_validate(model, Xtr, ytr, cv=cv, scoring=CV_SCORING)
    row = {"modelo": name, "ablacao": ablation}
    for k in CV_SCORING:
        row[f"{k}_media"] = res[f"test_{k}"].mean()
        row[f"{k}_dp"] = res[f"test_{k}"].std()
    cv_rows.append(row)
    test_rows.append({"modelo": name, "ablacao": ablation, **test_metrics(model, Xte, yte)})
    params_rows.append({"modelo": name, "escalonamento": scale,
                        "melhores_parametros": json.dumps({k.replace("clf__", ""): v
                                                           for k, v in gs.best_params_.items()}, default=str),
                        "f1_macro_cv_busca": gs.best_score_})

cv_df, te_df, pa_df = pd.DataFrame(cv_rows), pd.DataFrame(test_rows), pd.DataFrame(params_rows)
cv_df.round(4).to_csv(TAB / "supervisionado_cv.csv", index=False)
te_df.round(4).to_csv(TAB / "supervisionado_teste.csv", index=False)
pa_df.round(4).to_csv(TAB / "supervisionado_parametros.csv", index=False)
print(cv_df.round(3).to_string()); print(te_df.round(3).to_string()); print(pa_df.to_string())

main = [m for m, v in MODELS.items() if not v[3]]
# Matrizes de confusão (teste)
fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
for ax, m in zip(axes, main):
    ConfusionMatrixDisplay.from_estimator(best[m], Xte, yte, ax=ax, colorbar=False,
                                          display_labels=["Sem diab.", "Diabetes"])
    ax.set_title(m, fontsize=10); ax.set_xlabel("Classe prevista"); ax.set_ylabel("Classe real")
fig.suptitle("Matrizes de confusão no conjunto de teste"); fig.tight_layout()
fig.savefig(FIG / "supervisionado_confusao.png", dpi=150); plt.close(fig)

# Curvas ROC (teste)
fig, ax = plt.subplots(figsize=(5, 4))
for m in main:
    RocCurveDisplay.from_estimator(best[m], Xte, yte, ax=ax, name=m)
ax.plot([0, 1], [0, 1], "k--", lw=0.8)
ax.set_xlabel("Taxa de falsos positivos"); ax.set_ylabel("Taxa de verdadeiros positivos")
ax.set_title("Curvas ROC no teste"); fig.tight_layout()
fig.savefig(FIG / "supervisionado_roc.png", dpi=150); plt.close(fig)

# Comparação F1 macro CV x teste
fig, ax = plt.subplots(figsize=(7, 3.5))
x = np.arange(len(main)); w = 0.38
ax.bar(x - w / 2, cv_df.set_index("modelo").loc[main, "f1_macro_media"],
       w, yerr=cv_df.set_index("modelo").loc[main, "f1_macro_dp"], label="Validação cruzada (treino)", color="#4C72B0")
ax.bar(x + w / 2, te_df.set_index("modelo").loc[main, "f1_macro"], w, label="Teste final", color="#C44E52")
ax.set_xticks(x); ax.set_xticklabels(main, fontsize=8); ax.set_ylim(0.5, 0.85)
ax.set_ylabel("F1 macro"); ax.set_title("F1 macro: validação cruzada vs. teste"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "supervisionado_f1.png", dpi=150); plt.close(fig)

# Árvore: regras e visualização
tree = best["Árvore de Decisão"].named_steps["clf"]
cols = list(Xtr.columns)
open(TAB / "arvore_regras.txt", "w").write(export_text(tree, feature_names=cols, max_depth=4))
fig, ax = plt.subplots(figsize=(14, 6))
plot_tree(tree, feature_names=cols, class_names=["Sem diab.", "Diabetes"], filled=True,
          max_depth=3, fontsize=7, ax=ax, impurity=False)
ax.set_title("Árvore de decisão selecionada (primeiros 3 níveis)")
fig.tight_layout(); fig.savefig(FIG / "supervisionado_arvore.png", dpi=150); plt.close(fig)

# Importância (RF)
rf = best["Random Forest"].named_steps["clf"]
imp = pd.Series(rf.feature_importances_, index=cols).sort_values()
fig, ax = plt.subplots(figsize=(5, 3.5)); ax.barh(imp.index, imp.values, color="#55A868")
ax.set_xlabel("Importância (redução média de impureza)"); ax.set_title("Random Forest: importância dos atributos")
fig.tight_layout(); fig.savefig(FIG / "supervisionado_rf_importancia.png", dpi=150); plt.close(fig)
print("OK")
