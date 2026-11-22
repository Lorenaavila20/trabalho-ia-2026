"""Métricas e utilitários de avaliação (Parte 1)."""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)

CV_SCORING = {"accuracy": "accuracy", "precision_macro": "precision_macro",
              "recall_macro": "recall_macro", "f1_macro": "f1_macro", "roc_auc": "roc_auc"}


def positive_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def test_metrics(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(y, pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y, pred, average="macro"),
        "f1_macro": f1_score(y, pred, average="macro"),
        "roc_auc": roc_auc_score(y, positive_scores(model, X)),
    }
