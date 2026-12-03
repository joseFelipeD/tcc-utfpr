"""Agente visual: EfficientNet-B0 pre-treinada (ImageNet-1k, torchvision).

Estrategia A (E2): backbone congelado -> vetor de 1280 dimensoes (global
average pooling) -> classificador leve (regressao logistica).
Estrategia B (E3): ajuste fino de toda a rede com nova camada de 6 classes.

Pre-processamento comum: imagem -> RGB -> redimensiona para 256x256 (as imagens
da PAD-UFES-20 sao aproximadamente quadradas) -> recorte central 224x224 na
inferencia -> normalizacao ImageNet.
"""
from __future__ import annotations

import os
import random
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from torchvision.transforms import v2 as T

TAM_CACHE = 256
TAM_ENTRADA = 224
MEDIA = (0.485, 0.456, 0.406)
DESVIO = (0.229, 0.224, 0.225)


def fixar_sementes(semente: int = 42, deterministico: bool = True) -> None:
    random.seed(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)
    os.environ["PYTHONHASHSEED"] = str(semente)
    if deterministico:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _ler(caminho: str) -> np.ndarray:
    with Image.open(caminho) as im:
        im = im.convert("RGB").resize((TAM_CACHE, TAM_CACHE), Image.BICUBIC)
        return np.asarray(im, dtype=np.uint8)


def carregar_imagens(caminhos, n_threads: int = 8) -> torch.Tensor:
    """Decodifica e redimensiona as imagens -> tensor uint8 (N,3,256,256) em RAM."""
    with ThreadPoolExecutor(n_threads) as ex:
        arr = np.stack(list(ex.map(_ler, list(caminhos))))
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def transf_avaliacao():
    return T.Compose([
        T.CenterCrop(TAM_ENTRADA),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEDIA, DESVIO),
    ])


def transf_treino():
    return T.Compose([
        T.RandomResizedCrop(TAM_ENTRADA, scale=(0.6, 1.0), ratio=(0.85, 1.18), antialias=True),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomApply([T.RandomRotation(30)], p=0.5),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(MEDIA, DESVIO),
    ])


class DatasetTensor(torch.utils.data.Dataset):
    def __init__(self, imagens: torch.Tensor, rotulos=None, transf=None):
        self.imagens, self.rotulos, self.transf = imagens, rotulos, transf

    def __len__(self):
        return len(self.imagens)

    def __getitem__(self, i):
        x = self.transf(self.imagens[i]) if self.transf else self.imagens[i]
        y = -1 if self.rotulos is None else int(self.rotulos[i])
        return x, y


def efficientnet_b0(n_classes: int | None = None, dropout: float = 0.2) -> nn.Module:
    m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    if n_classes is None:
        m.classifier = nn.Identity()  # saida = 1280 caracteristicas
    else:
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(1280, n_classes))
    return m


@torch.no_grad()
def inferir(modelo: nn.Module, imagens: torch.Tensor, transf, dispositivo, lote: int = 64,
            amp: bool = True) -> np.ndarray:
    """Aplica o modelo (modo eval) e devolve as saidas em numpy float32."""
    modelo.eval()
    saidas = []
    for i in range(0, len(imagens), lote):
        x = torch.stack([transf(im) for im in imagens[i:i + lote]]).to(dispositivo, non_blocking=True)
        with torch.autocast(device_type=dispositivo.type, dtype=torch.float16, enabled=amp):
            saidas.append(modelo(x).float().cpu())
    return torch.cat(saidas).numpy()
