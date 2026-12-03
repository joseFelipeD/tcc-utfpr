"""Backbones visuais pre-treinados (experimento E7: comparacao de arquiteturas).

Todos usam pesos publicos, entrada 224x224 e normalizacao ImageNet:
- efficientnet_b0  torchvision IMAGENET1K_V1   (ja avaliado em E2/E3)
- resnet50         torchvision IMAGENET1K_V2   CNN classica, 25,6 M param.
- convnext_tiny    torchvision IMAGENET1K_V1   CNN moderna, 28,6 M param.
- vit_b_16         torchvision IMAGENET1K_V1   Vision Transformer supervisionado, 86,6 M param.
- dinov2_vits14    timm vit_small_patch14_dinov2.lvd142m (pesos safetensors)
                   ViT auto-supervisionado (DINOv2, Meta), 21,6 M param.

Parametros fixados a priori (sem busca): CNNs usam lr de backbone 1e-4 e
transformers 2e-5 (convencao usual de fine-tuning de ViT); o ViT-B usa lote
fisico 16 com acumulacao 2 (lote efetivo 32) por limite de memoria.
"""
from __future__ import annotations

import torch.nn as nn
from torchvision import models

BACKBONES = {
    "efficientnet_b0": dict(dim=1280, familia="cnn", lr_backbone=1e-4, lote=32, acum=1),
    "resnet50": dict(dim=2048, familia="cnn", lr_backbone=1e-4, lote=32, acum=1),
    "convnext_tiny": dict(dim=768, familia="cnn", lr_backbone=1e-4, lote=32, acum=1),
    "vit_b_16": dict(dim=768, familia="transformer", lr_backbone=2e-5, lote=16, acum=2),
    "dinov2_vits14": dict(dim=384, familia="transformer", lr_backbone=2e-5, lote=32, acum=1),
}


def criar_extrator(nome: str) -> nn.Module:
    """Backbone pre-treinado cuja saida e o vetor de caracteristicas (sem classificador)."""
    if nome == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier = nn.Identity()
    elif nome == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Identity()
    elif nome == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Identity()  # mantem LayerNorm2d + Flatten
    elif nome == "vit_b_16":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        m.heads = nn.Identity()  # token [CLS]
    elif nome == "dinov2_vits14":
        import timm
        m = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
    else:
        raise ValueError(nome)
    return m


class ModeloVisual(nn.Module):
    def __init__(self, nome: str, n_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.backbone = criar_extrator(nome)
        self.cabeca = nn.Sequential(nn.Dropout(dropout), nn.Linear(BACKBONES[nome]["dim"], n_classes))

    def forward(self, x):
        return self.cabeca(self.backbone(x))
