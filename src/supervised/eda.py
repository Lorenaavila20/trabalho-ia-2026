"""Análise exploratória (Parte 1). Gera tabelas e figuras em results/."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from preprocess import ROOT, load_raw, load_clean, TARGET, ZERO_AS_MISSING

TAB, FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

raw, df = load_raw(), load_clean()
info = {
    "n_amostras": int(raw.shape[0]), "n_atributos": int(raw.shape[1] - 1),
    "duplicatas": int(raw.duplicated().sum()),
    "alvo_contagem": raw[TARGET].value_counts().to_dict(),
    "alvo_proporcao": raw[TARGET].value_counts(normalize=True).round(4).to_dict(),
    "zeros_por_coluna": {c: int((raw[c] == 0).sum()) for c in ZERO_AS_MISSING},
    "pct_ausente_apos_regra": (df.isna().mean() * 100).round(2).to_dict(),
}
json.dump(info, open(TAB / "eda_info.json", "w"), indent=2, default=int)
raw.describe().T.round(3).to_csv(TAB / "eda_describe.csv")
print(json.dumps(info, indent=2, default=int))

# Distribuição do alvo
fig, ax = plt.subplots(figsize=(4, 3))
vc = raw[TARGET].value_counts().sort_index()
ax.bar(["Sem diabetes (0)", "Diabetes (1)"], vc.values, color=["#4C72B0", "#C44E52"])
for i, v in enumerate(vc.values):
    ax.text(i, v + 5, str(v), ha="center")
ax.set_ylabel("Número de pacientes"); ax.set_title("Distribuição da variável-alvo")
fig.tight_layout(); fig.savefig(FIG / "eda_alvo.png", dpi=150); plt.close(fig)

# Valores ausentes (zeros codificados)
fig, ax = plt.subplots(figsize=(5, 3))
miss = df[ZERO_AS_MISSING].isna().mean() * 100
ax.barh(miss.index, miss.values, color="#DD8452")
ax.set_xlabel("% de valores ausentes (zeros impossíveis)"); ax.set_title("Ausentes por atributo")
fig.tight_layout(); fig.savefig(FIG / "eda_ausentes.png", dpi=150); plt.close(fig)

# Histogramas por classe
feats = [c for c in df.columns if c != TARGET]
fig, axes = plt.subplots(2, 4, figsize=(11, 5))
for ax, c in zip(axes.ravel(), feats):
    for k, col in [(0, "#4C72B0"), (1, "#C44E52")]:
        ax.hist(df.loc[df[TARGET] == k, c].dropna(), bins=20, alpha=0.6, color=col, label=f"classe {k}")
    ax.set_title(c, fontsize=9); ax.set_ylabel("Frequência", fontsize=8)
axes[0, 0].legend(fontsize=7)
fig.suptitle("Distribuição dos atributos por classe (ausentes removidos do gráfico)")
fig.tight_layout(); fig.savefig(FIG / "eda_histogramas.png", dpi=150); plt.close(fig)

# Correlação
corr = df.corr(numeric_only=True)
corr.round(3).to_csv(TAB / "eda_correlacao.csv")
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
fig.colorbar(im, ax=ax, label="Correlação de Pearson"); ax.set_title("Matriz de correlação")
fig.tight_layout(); fig.savefig(FIG / "eda_correlacao.png", dpi=150); plt.close(fig)
