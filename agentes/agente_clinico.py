"""Agente clinico: Random Forest sobre metadados clinicos da PAD-UFES-20.

- Treinado com UMA observacao por lesao (chave patient_id+lesion_id), pois os
  metadados sao identicos entre imagens da mesma lesao; isso evita que lesoes
  com varias fotos tenham peso maior.
- As predicoes sao geradas por lesao e replicadas para cada imagem da lesao.
- Codificadores/imputadores ficam dentro do Pipeline e sao ajustados apenas
  com o conjunto de treino.
- Nunca usados como atributos: diagnostic, biopsed, patient_id, lesion_id, img_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .comum import CLASSES, SEMENTE

PROIBIDAS = {"diagnostic", "biopsed", "patient_id", "lesion_id", "img_id", "image_path"}

# Conjunto base: variaveis completas e clinicamente pertinentes.
NUM_BASE = ["age"]
CAT_BASE = ["region", "itch", "grew", "hurt", "changed", "bleed", "elevation"]

# Conjunto estendido: adiciona variaveis com ~35% de ausencia.
# ATENCAO: a ausencia nessas variaveis ocorre somente em lesoes nao biopsiadas
# (BCC, MEL e SCC nunca tem ausencia), portanto o padrao de ausencia funciona
# como substituto do atributo proibido "biopsed".
NUM_EXT = ["age", "fitspatrick", "diameter_1", "diameter_2"]
CAT_EXT = CAT_BASE + [
    "smoke", "drink", "background_father", "background_mother", "pesticide",
    "gender", "skin_cancer_history", "cancer_history", "has_piped_water",
    "has_sewage_system",
]

CONJUNTOS = {
    "base": (NUM_BASE, CAT_BASE),
    "estendido": (NUM_EXT, CAT_EXT),
}


def _preparar_cat(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    # Valores ausentes e "UNK" viram categorias explicitas (texto).
    return df[cols].astype(object).where(df[cols].notna(), "AUSENTE").astype(str)


class AgenteClinico:
    def __init__(self, conjunto: str = "base", **params_rf):
        self.conjunto = conjunto
        self.num, self.cat = CONJUNTOS[conjunto]
        assert not (set(self.num) | set(self.cat)) & PROIBIDAS
        params = dict(n_estimators=500, n_jobs=-1, random_state=SEMENTE, class_weight="balanced")
        params.update(params_rf)
        self.params_rf = params
        prep = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), self.num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.cat),
        ])
        self.pipe = Pipeline([("prep", prep), ("rf", RandomForestClassifier(**params))])

    def _X(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for c in self.num:
            X[c] = pd.to_numeric(df[c], errors="coerce")
        X[self.cat] = _preparar_cat(df, self.cat)
        return X

    @staticmethod
    def por_lesao(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop_duplicates("lesao_id").reset_index(drop=True)

    def treinar(self, df_treino: pd.DataFrame) -> "AgenteClinico":
        les = self.por_lesao(df_treino)
        self.pipe.fit(self._X(les), les["diagnostic"])
        assert list(self.pipe.classes_) == CLASSES
        self.n_lesoes_treino = len(les)
        return self

    def prever_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probabilidades por imagem (replicadas a partir da lesao)."""
        les = self.por_lesao(df)
        p = self.pipe.predict_proba(self._X(les))
        mapa = dict(zip(les["lesao_id"], p))
        return np.vstack([mapa[k] for k in df["lesao_id"]])

    def importancias(self) -> pd.Series:
        nomes = self.pipe.named_steps["prep"].get_feature_names_out()
        imp = self.pipe.named_steps["rf"].feature_importances_
        return pd.Series(imp, index=nomes).sort_values(ascending=False)
