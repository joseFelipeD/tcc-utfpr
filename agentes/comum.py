"""Utilitarios compartilhados pelos agentes e scripts do TCC (PAD-UFES-20).

Convencoes:
- Unidade principal de avaliacao: IMAGEM (uma linha por img_id).
- Unidade secundaria: LESAO, identificada pela chave composta
  "patient_id + lesion_id" (lesion_id sozinho NAO e unico na PAD-UFES-20).
  Na analise por lesao, as probabilidades das imagens da mesma lesao sao
  promediadas e a classe final e o argmax.
- Arquivos de predicao: uma linha por imagem, colunas
  img_id, patient_id, lesao_id, y_true, prob_<CLASSE>..., pred
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

RAIZ = Path(__file__).resolve().parents[1]
DIR_RESULTADOS = RAIZ / "resultados"
DIR_PREDICOES = DIR_RESULTADOS / "predicoes"
DIR_METRICAS = DIR_RESULTADOS / "metricas"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"
DIR_MODELOS = RAIZ / "modelos"

CLASSES = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
NOMES_CLASSES = {
    "ACK": "ceratose actinica",
    "BCC": "carcinoma basocelular",
    "MEL": "melanoma",
    "NEV": "nevo melanocitico",
    "SCC": "carcinoma espinocelular",
    "SEK": "ceratose seborreica",
}
COLS_PROB = [f"prob_{c}" for c in CLASSES]
SEMENTE = 42

ARQ_DIVISAO = {
    "treino": DIR_RESULTADOS / "treino.csv",
    "validacao": DIR_RESULTADOS / "validacao.csv",
    "teste": DIR_RESULTADOS / "teste.csv",
}


def garantir_dirs() -> None:
    for d in (DIR_PREDICOES, DIR_METRICAS, DIR_FIGURAS, DIR_MODELOS):
        d.mkdir(parents=True, exist_ok=True)


def carregar_divisao(nome: str) -> pd.DataFrame:
    """Le um dos CSVs de divisao (sem modifica-los) e adiciona colunas auxiliares."""
    df = pd.read_csv(ARQ_DIVISAO[nome])
    df["lesao_id"] = df["patient_id"].astype(str) + "_" + df["lesion_id"].astype(str)
    df["caminho_abs"] = [str(RAIZ / Path(p.replace("\\", "/"))) for p in df["image_path"]]
    df["y"] = df["diagnostic"].map({c: i for i, c in enumerate(CLASSES)})
    if df["y"].isna().any():
        raise ValueError(f"Diagnostico fora das 6 classes em {nome}")
    df["y"] = df["y"].astype(int)
    return df


def montar_predicoes(df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    probs = np.asarray(probs, dtype=float)
    out = pd.DataFrame({
        "img_id": df["img_id"].values,
        "patient_id": df["patient_id"].values,
        "lesao_id": df["lesao_id"].values,
        "y_true": df["diagnostic"].values,
    })
    for j, c in enumerate(COLS_PROB):
        out[c] = probs[:, j]
    out["pred"] = [CLASSES[i] for i in probs.argmax(1)]
    return out


def agregar_por_lesao(pred: pd.DataFrame) -> pd.DataFrame:
    """Media das probabilidades por lesao (chave composta)."""
    g = pred.groupby("lesao_id")
    les = g[COLS_PROB].mean()
    les["y_true"] = g["y_true"].first()
    les["n_imagens"] = g.size()
    les["pred"] = [CLASSES[i] for i in les[COLS_PROB].values.argmax(1)]
    return les.reset_index()


def calcular_metricas(y_true, y_pred, probs: np.ndarray | None = None) -> dict:
    """Metricas multiclasse. y_true/y_pred em rotulos de texto."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0
    )
    m = {
        "n": int(len(y_true)),
        "acuracia": float(accuracy_score(y_true, y_pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=CLASSES, average="macro", zero_division=0)),
        "f1_ponderado": float(f1_score(y_true, y_pred, labels=CLASSES, average="weighted", zero_division=0)),
        "por_classe": {
            c: {"precisao": float(p[i]), "revocacao": float(r[i]), "f1": float(f[i]), "suporte": int(s[i])}
            for i, c in enumerate(CLASSES)
        },
        "matriz_confusao": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
    }
    if probs is not None:
        probs = np.asarray(probs, dtype=float)
        probs = probs / probs.sum(1, keepdims=True)
        y_idx = np.array([CLASSES.index(c) for c in y_true])
        try:
            m["auroc_macro_ovr"] = float(roc_auc_score(y_idx, probs, multi_class="ovr", average="macro", labels=list(range(6))))
            m["auroc_por_classe"] = {
                c: float(roc_auc_score((y_idx == i).astype(int), probs[:, i])) for i, c in enumerate(CLASSES)
            }
        except ValueError as e:  # classe ausente
            m["auroc_macro_ovr"] = None
            m["auroc_erro"] = str(e)
    return m


def metricas_de_predicoes(pred: pd.DataFrame, com_probs: bool = True) -> dict:
    """Metricas por imagem e por lesao a partir de um DataFrame de predicoes."""
    probs = pred[COLS_PROB].values if com_probs else None
    out = {"imagem": calcular_metricas(pred["y_true"], pred["pred"], probs)}
    if com_probs:
        les = agregar_por_lesao(pred)
        out["lesao"] = calcular_metricas(les["y_true"], les["pred"], les[COLS_PROB].values)
    else:  # voto majoritario por lesao (empate -> primeira imagem)
        g = pred.groupby("lesao_id")
        les = pd.DataFrame({
            "y_true": g["y_true"].first(),
            "pred": g["pred"].agg(lambda s: s.value_counts().index[0]),
        })
        out["lesao"] = calcular_metricas(les["y_true"], les["pred"])
    return out


def resumo_linha(m: dict) -> str:
    s = (f"acc={m['acuracia']:.3f} bacc={m['acuracia_balanceada']:.3f} "
         f"macroF1={m['macro_f1']:.3f}")
    if m.get("auroc_macro_ovr") is not None:
        s += f" AUROC={m['auroc_macro_ovr']:.3f}"
    s += " | F1/classe: " + " ".join(f"{c}={m['por_classe'][c]['f1']:.2f}" for c in CLASSES)
    return s


def salvar_json(obj, caminho: Path) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)


def info_ambiente() -> dict:
    info = {
        "data_hora": time.strftime("%Y-%m-%d %H:%M:%S"),
        "python": sys.version,
        "plataforma": platform.platform(),
        "processador": platform.processor(),
    }
    for mod in ("numpy", "pandas", "sklearn", "torch", "torchvision", "PIL"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
            info["cudnn"] = torch.backends.cudnn.version()
    except Exception:
        pass
    try:
        import psutil
        info["ram_total_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
    except Exception:
        pass
    return info
