# E7: backbones visuais pre-treinados (ordenado pelo macro-F1 de VALIDACAO)

Fine-tuning: media ± desvio-padrao de 3 sementes (42, 7, 123). Congelado: execucao unica (deterministica).

| Backbone | Estrategia | Param. (M) | Macro-F1 val | Macro-F1 teste | AUROC teste | F1 SCC teste | F1 MEL teste | Treino (s) | Inferencia (ms/img) | Pico GPU (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny | fine-tuning | 27.8 | 0.678 ± 0.004 | 0.666 ± 0.001 | 0.902 ± 0.006 | 0.34 | 0.50 | 286 | 1.11 | 2301 |
| ResNet-50 | fine-tuning | 23.5 | 0.644 ± 0.007 | 0.645 ± 0.013 | 0.883 ± 0.023 | 0.22 | 0.74 | 253 | 1.02 | 1717 |
| ViT-B/16 | fine-tuning | 85.8 | 0.644 ± 0.017 | 0.676 ± 0.027 | 0.910 ± 0.006 | 0.28 | 0.69 | 627 | 2.00 | 2631 |
| EfficientNet-B0 | fine-tuning | 4.0 | 0.643 ± 0.015 | 0.643 ± 0.000 | 0.906 ± 0.009 | 0.28 | 0.60 | 247 | 0.70 | 1459 |
| DINOv2 ViT-S/14 | fine-tuning | 21.6 | 0.631 ± 0.021 | 0.662 ± 0.047 | 0.925 ± 0.010 | 0.28 | 0.58 | 228 | 0.99 | 1860 |
| DINOv2 ViT-S/14 | congelado | 21.6 | 0.582 | 0.576 | 0.893 | 0.27 | 0.38 | 2 | 1.08 | 320 |
| ConvNeXt-Tiny | congelado | 27.8 | 0.561 | 0.589 | 0.892 | 0.24 | 0.57 | 3 | 1.23 | 596 |
| ViT-B/16 | congelado | 85.8 | 0.544 | 0.584 | 0.887 | 0.33 | 0.43 | 5 | 2.11 | 705 |
| EfficientNet-B0 | congelado | 4.0 | 0.540 | 0.525 | 0.874 | 0.33 | 0.18 | 5 | 1.00 | 373 |
| ResNet-50 | congelado | 23.5 | 0.490 | 0.503 | 0.840 | 0.19 | 0.38 | 3 | 1.25 | 471 |
