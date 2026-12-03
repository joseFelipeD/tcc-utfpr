# Etapa D: validacao cruzada por paciente (5 particoes; 2.298 imagens fora da amostra)

| Metodo | Macro-F1 agregado [IC 95%] | Macro-F1 por particao (media ± dp) | Acur. balanc. | F1 SCC | F1 MEL | Invalidas |
|---|---:|---:|---:|---:|---:|---:|
| E4 produto + ConvNeXt | 0.704 [0.673; 0.731] | 0.706 ± 0.012 | 0.724 | 0.42 | 0.58 | 0 |
| E4 media + ConvNeXt | 0.700 [0.670; 0.726] | 0.698 ± 0.019 | 0.711 | 0.40 | 0.64 | 0 |
| E5 Gemma 2 9B + ConvNeXt | 0.693 [0.662; 0.719] | 0.690 ± 0.033 | 0.697 | 0.40 | 0.62 | 0 |
| E4 produto + EfficientNet | 0.692 [0.662; 0.720] | 0.690 ± 0.017 | 0.701 | 0.33 | 0.64 | 0 |
| E4 media + EfficientNet | 0.674 [0.643; 0.702] | 0.673 ± 0.015 | 0.685 | 0.33 | 0.60 | 0 |
| E4 ponderada + ConvNeXt | 0.669 [0.637; 0.697] | 0.666 ± 0.042 | 0.682 | 0.39 | 0.56 | 0 |
| E4 ponderada + EfficientNet | 0.666 [0.635; 0.694] | 0.664 ± 0.030 | 0.677 | 0.30 | 0.63 | 0 |
| E5 Llama 3.1 8B + EfficientNet | 0.637 [0.605; 0.667] | 0.638 ± 0.025 | 0.654 | 0.27 | 0.53 | 0 |
| Visual ConvNeXt-Tiny (FT) | 0.633 [0.602; 0.661] | 0.633 ± 0.044 | 0.656 | 0.34 | 0.49 | 0 |
| Visual EfficientNet-B0 (FT) | 0.594 [0.561; 0.624] | 0.591 ± 0.028 | 0.612 | 0.27 | 0.48 | 0 |
| E1 Clinico (RF) | 0.573 [0.541; 0.602] | 0.571 ± 0.015 | 0.616 | 0.27 | 0.43 | 0 |

## Diferencas pareadas (agregado, bootstrap por paciente)

| comparacao                                                   |    dif | ic95             |   P(dif<=0) |
|:-------------------------------------------------------------|-------:|:-----------------|------------:|
| E4 ponderada + EfficientNet - Visual EfficientNet-B0 (FT)    |  0.072 | [0.049; 0.097]   |       0.000 |
| E4 ponderada + EfficientNet - E1 Clinico (RF)                |  0.093 | [0.065; 0.121]   |       0.000 |
| E4 produto + ConvNeXt - Visual ConvNeXt-Tiny (FT)            |  0.071 | [0.047; 0.093]   |       0.000 |
| E4 produto + ConvNeXt - E1 Clinico (RF)                      |  0.131 | [0.101; 0.162]   |       0.000 |
| E5 Llama 3.1 8B + EfficientNet - Visual EfficientNet-B0 (FT) |  0.043 | [0.028; 0.058]   |       0.000 |
| E5 Llama 3.1 8B + EfficientNet - E4 ponderada + EfficientNet | -0.029 | [-0.051; -0.008] |       0.997 |
| E5 Gemma 2 9B + ConvNeXt - Visual ConvNeXt-Tiny (FT)         |  0.059 | [0.040; 0.080]   |       0.000 |
| E5 Gemma 2 9B + ConvNeXt - E4 produto + ConvNeXt             | -0.011 | [-0.029; 0.006]  |       0.893 |
| Visual ConvNeXt-Tiny (FT) - Visual EfficientNet-B0 (FT)      |  0.039 | [0.006; 0.072]   |       0.014 |
