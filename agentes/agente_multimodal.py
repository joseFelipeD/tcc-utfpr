"""E6 - Fusao intermediaria (referencia multimodal tradicional).

EfficientNet-B0 (ImageNet) -> 1280 caracteristicas  \
                                                     concat -> Dropout -> Linear(6)
metadados clinicos base -> MLP (-> 64)              /

Abordagem usual na literatura da PAD-UFES-20 (concatenacao de caracteristicas
da imagem com metadados; p.ex. Pacheco & Krohling, 2020), treinada de ponta a
ponta. Usa os MESMOS atributos clinicos base do E1 (age, region, itch, grew,
hurt, changed, bleed, elevation), codificados com transformacoes ajustadas
somente no treino.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .agente_clinico import CAT_BASE, NUM_BASE, _preparar_cat
from .agente_visual import efficientnet_b0


class CodificadorMetadados:
    def __init__(self):
        self.ct = ColumnTransformer([
            ("num", StandardScaler(), NUM_BASE),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_BASE),
        ])

    def _X(self, df):
        X = pd.DataFrame({c: pd.to_numeric(df[c], errors="coerce") for c in NUM_BASE}, index=df.index)
        X[CAT_BASE] = _preparar_cat(df, CAT_BASE)
        return X

    def ajustar(self, df_treino):
        self.ct.fit(self._X(df_treino))
        return self

    def transformar(self, df) -> torch.Tensor:
        return torch.tensor(np.asarray(self.ct.transform(self._X(df)), dtype=np.float32))

    @property
    def dim(self):
        return len(self.ct.get_feature_names_out())


class FusaoIntermediaria(nn.Module):
    def __init__(self, dim_meta: int, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.cnn = efficientnet_b0(None)  # saida 1280
        self.meta = nn.Sequential(nn.Linear(dim_meta, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2))
        self.cabeca = nn.Sequential(nn.Dropout(dropout), nn.Linear(1280 + 64, n_classes))

    def forward(self, x, m):
        return self.cabeca(torch.cat([self.cnn(x), self.meta(m)], 1))


class DatasetImgMeta(torch.utils.data.Dataset):
    def __init__(self, imagens, meta, rotulos=None, transf=None):
        self.imagens, self.meta, self.rotulos, self.transf = imagens, meta, rotulos, transf

    def __len__(self):
        return len(self.imagens)

    def __getitem__(self, i):
        x = self.transf(self.imagens[i]) if self.transf else self.imagens[i]
        return x, self.meta[i], (-1 if self.rotulos is None else int(self.rotulos[i]))


@torch.no_grad()
def inferir_fusao(modelo, imagens, meta, transf, disp, lote=64):
    modelo.eval()
    saidas = []
    for i in range(0, len(imagens), lote):
        x = torch.stack([transf(im) for im in imagens[i:i + lote]]).to(disp)
        with torch.autocast("cuda", dtype=torch.float16):
            saidas.append(modelo(x, meta[i:i + lote].to(disp)).float().cpu())
    return torch.softmax(torch.cat(saidas), 1).numpy()
