"""Carga, limpeza determinística e pipelines de pré-processamento (Parte 1)."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "diabetes.csv"
SEED = 42
TARGET = "Outcome"
# Em Glucose, BloodPressure, SkinThickness, Insulin e BMI o valor 0 é fisiologicamente impossível:
# trata-se de ausência codificada como zero (regra do domínio, não aprendida dos dados).
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW)


def load_clean() -> pd.DataFrame:
    df = load_raw().copy()
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    return df


def split(df: pd.DataFrame):
    """Divisão estratificada 80/20 feita ANTES de qualquer transformação aprendida."""
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def make_pipeline(model, scale: bool) -> Pipeline:
    """Imputação (mediana) e, opcionalmente, padronização — ajustadas só nos folds de treino."""
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    steps.append(("clf", model))
    return Pipeline(steps)
