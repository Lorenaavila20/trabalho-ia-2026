"""Baixa a base Pima Indians Diabetes e salva em data/raw/diabetes.csv (com cabeçalho).

Origem original: UCI Machine Learning Repository / Kaggle (uciml/pima-indians-diabetes-database).
Este script usa um espelho público no GitHub (jbrownlee/Datasets) com o mesmo conteúdo,
pois ele não exige login. Alternativa: baixar o CSV do Kaggle e salvar em data/raw/diabetes.csv.
"""
from pathlib import Path
import urllib.request
import pandas as pd

URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
COLS = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin",
        "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]
OUT = Path(__file__).resolve().parent / "raw" / "diabetes.csv"

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    urllib.request.urlretrieve(URL, tmp)
    df = pd.read_csv(tmp, header=None, names=COLS)
    tmp.unlink()
    df.to_csv(OUT, index=False)
    print(f"Salvo {OUT} com {df.shape[0]} linhas e {df.shape[1]} colunas")
