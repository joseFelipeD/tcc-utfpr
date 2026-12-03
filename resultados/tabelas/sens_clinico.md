# Sensibilidade ao agente clinico (RF x XGBoost x CatBoost), prompt P1_direto, teste por imagem

E4 recalculada com o mesmo agente clinico; regra escolhida na validacao. Medias sobre os 5 agentes visuais.

## Medias por LLM e agente clinico

| LLM          |   ('llm_teste', 'CatBoost') |   ('llm_teste', 'Random Forest') |   ('llm_teste', 'XGBoost') |   ('e4_teste', 'CatBoost') |   ('e4_teste', 'Random Forest') |   ('e4_teste', 'XGBoost') |   ('dif_llm_e4', 'CatBoost') |   ('dif_llm_e4', 'Random Forest') |   ('dif_llm_e4', 'XGBoost') |
|:-------------|----------------------------:|---------------------------------:|---------------------------:|---------------------------:|--------------------------------:|--------------------------:|-----------------------------:|----------------------------------:|----------------------------:|
| Gemma 2 9B   |                       0.707 |                            0.725 |                      0.699 |                      0.722 |                           0.725 |                     0.691 |                       -0.015 |                             0.000 |                       0.008 |
| Llama 3.1 8B |                       0.666 |                            0.666 |                      0.665 |                      0.722 |                           0.725 |                     0.691 |                       -0.057 |                            -0.059 |                      -0.026 |
| Llama 3.2 3B |                       0.416 |                            0.421 |                      0.411 |                      0.722 |                           0.725 |                     0.691 |                       -0.306 |                            -0.304 |                      -0.280 |
| Qwen2.5 7B   |                       0.703 |                            0.674 |                      0.693 |                      0.722 |                           0.725 |                     0.691 |                       -0.019 |                            -0.051 |                       0.002 |


## Numero de combinacoes (de 5) em que a LLM e significativamente melhor / pior que a E4

| LLM          |   ('llm_melhor', 'CatBoost') |   ('llm_melhor', 'Random Forest') |   ('llm_melhor', 'XGBoost') |   ('llm_pior', 'CatBoost') |   ('llm_pior', 'Random Forest') |   ('llm_pior', 'XGBoost') |
|:-------------|-----------------------------:|----------------------------------:|----------------------------:|---------------------------:|--------------------------------:|--------------------------:|
| Gemma 2 9B   |                            0 |                                 1 |                           0 |                          0 |                               0 |                         0 |
| Llama 3.1 8B |                            0 |                                 0 |                           0 |                          4 |                               3 |                         0 |
| Llama 3.2 3B |                            0 |                                 0 |                           0 |                          5 |                               5 |                         5 |
| Qwen2.5 7B   |                            0 |                                 0 |                           0 |                          0 |                               2 |                         0 |


## Tabela completa

| clinico       | LLM          | visual   |   llm_val |   llm_teste | e4_regra         |   e4_val |   e4_teste |   dif_llm_e4 |   dif_ic_inf |   dif_ic_sup |   invalidas |
|:--------------|:-------------|:---------|----------:|------------:|:-----------------|---------:|-----------:|-------------:|-------------:|-------------:|------------:|
| Random Forest | Gemma 2 9B   | e3       |     0.740 |       0.713 | ponderada w=0.6  |    0.770 |      0.707 |        0.006 |       -0.060 |        0.061 |           0 |
| Random Forest | Llama 3.1 8B | e3       |     0.689 |       0.671 | ponderada w=0.6  |    0.770 |      0.707 |       -0.037 |       -0.117 |        0.035 |           0 |
| Random Forest | Qwen2.5 7B   | e3       |     0.723 |       0.696 | ponderada w=0.6  |    0.770 |      0.707 |       -0.012 |       -0.091 |        0.058 |           0 |
| Random Forest | Llama 3.2 3B | e3       |     0.459 |       0.411 | ponderada w=0.6  |    0.770 |      0.707 |       -0.297 |       -0.364 |       -0.222 |           0 |
| Random Forest | Gemma 2 9B   | convnext |     0.756 |       0.696 | produto          |    0.774 |      0.747 |       -0.051 |       -0.129 |        0.017 |           0 |
| Random Forest | Llama 3.1 8B | convnext |     0.712 |       0.667 | produto          |    0.774 |      0.747 |       -0.080 |       -0.153 |       -0.017 |           0 |
| Random Forest | Qwen2.5 7B   | convnext |     0.729 |       0.667 | produto          |    0.774 |      0.747 |       -0.080 |       -0.150 |       -0.019 |           0 |
| Random Forest | Llama 3.2 3B | convnext |     0.479 |       0.434 | produto          |    0.774 |      0.747 |       -0.312 |       -0.377 |       -0.241 |           0 |
| Random Forest | Gemma 2 9B   | resnet50 |     0.710 |       0.721 | produto          |    0.748 |      0.661 |        0.060 |        0.003 |        0.125 |           0 |
| Random Forest | Llama 3.1 8B | resnet50 |     0.672 |       0.649 | produto          |    0.748 |      0.661 |       -0.011 |       -0.062 |        0.043 |           0 |
| Random Forest | Qwen2.5 7B   | resnet50 |     0.673 |       0.651 | produto          |    0.748 |      0.661 |       -0.010 |       -0.056 |        0.043 |           0 |
| Random Forest | Llama 3.2 3B | resnet50 |     0.467 |       0.405 | produto          |    0.748 |      0.661 |       -0.255 |       -0.309 |       -0.198 |           0 |
| Random Forest | Gemma 2 9B   | vitb16   |     0.719 |       0.746 | ponderada w=0.65 |    0.740 |      0.740 |        0.006 |       -0.035 |        0.048 |           0 |
| Random Forest | Llama 3.1 8B | vitb16   |     0.712 |       0.678 | ponderada w=0.65 |    0.740 |      0.740 |       -0.062 |       -0.124 |       -0.006 |           0 |
| Random Forest | Qwen2.5 7B   | vitb16   |     0.693 |       0.702 | ponderada w=0.65 |    0.740 |      0.740 |       -0.038 |       -0.095 |        0.011 |           0 |
| Random Forest | Llama 3.2 3B | vitb16   |     0.456 |       0.433 | ponderada w=0.65 |    0.740 |      0.740 |       -0.306 |       -0.374 |       -0.228 |           0 |
| Random Forest | Gemma 2 9B   | dinov2   |     0.684 |       0.749 | produto          |    0.736 |      0.770 |       -0.021 |       -0.106 |        0.038 |           0 |
| Random Forest | Llama 3.1 8B | dinov2   |     0.647 |       0.663 | produto          |    0.736 |      0.770 |       -0.107 |       -0.190 |       -0.046 |           0 |
| Random Forest | Qwen2.5 7B   | dinov2   |     0.668 |       0.656 | produto          |    0.736 |      0.770 |       -0.115 |       -0.205 |       -0.054 |           0 |
| Random Forest | Llama 3.2 3B | dinov2   |     0.410 |       0.421 | produto          |    0.736 |      0.770 |       -0.349 |       -0.430 |       -0.263 |           0 |
| XGBoost       | Gemma 2 9B   | e3       |     0.741 |       0.697 | produto          |    0.761 |      0.679 |        0.018 |       -0.024 |        0.066 |           0 |
| XGBoost       | Llama 3.1 8B | e3       |     0.742 |       0.642 | produto          |    0.761 |      0.679 |       -0.037 |       -0.087 |        0.008 |           0 |
| XGBoost       | Qwen2.5 7B   | e3       |     0.730 |       0.694 | produto          |    0.761 |      0.679 |        0.015 |       -0.047 |        0.078 |           0 |
| XGBoost       | Llama 3.2 3B | e3       |     0.463 |       0.414 | produto          |    0.761 |      0.679 |       -0.265 |       -0.339 |       -0.189 |           0 |
| XGBoost       | Gemma 2 9B   | convnext |     0.748 |       0.705 | produto          |    0.785 |      0.726 |       -0.021 |       -0.075 |        0.032 |           0 |
| XGBoost       | Llama 3.1 8B | convnext |     0.731 |       0.687 | produto          |    0.785 |      0.726 |       -0.039 |       -0.103 |        0.025 |           0 |
| XGBoost       | Qwen2.5 7B   | convnext |     0.730 |       0.696 | produto          |    0.785 |      0.726 |       -0.030 |       -0.077 |        0.015 |           0 |
| XGBoost       | Llama 3.2 3B | convnext |     0.468 |       0.430 | produto          |    0.785 |      0.726 |       -0.296 |       -0.367 |       -0.222 |           0 |
| XGBoost       | Gemma 2 9B   | resnet50 |     0.743 |       0.684 | produto          |    0.778 |      0.640 |        0.044 |       -0.035 |        0.132 |           0 |
| XGBoost       | Llama 3.1 8B | resnet50 |     0.713 |       0.657 | produto          |    0.778 |      0.640 |        0.016 |       -0.061 |        0.101 |           0 |
| XGBoost       | Qwen2.5 7B   | resnet50 |     0.714 |       0.711 | produto          |    0.778 |      0.640 |        0.070 |       -0.012 |        0.146 |           0 |
| XGBoost       | Llama 3.2 3B | resnet50 |     0.461 |       0.389 | produto          |    0.778 |      0.640 |       -0.251 |       -0.335 |       -0.162 |           0 |
| XGBoost       | Gemma 2 9B   | vitb16   |     0.733 |       0.693 | produto          |    0.756 |      0.728 |       -0.035 |       -0.084 |        0.014 |           0 |
| XGBoost       | Llama 3.1 8B | vitb16   |     0.732 |       0.686 | produto          |    0.756 |      0.728 |       -0.042 |       -0.106 |        0.015 |           0 |
| XGBoost       | Qwen2.5 7B   | vitb16   |     0.681 |       0.711 | produto          |    0.756 |      0.728 |       -0.017 |       -0.070 |        0.032 |           0 |
| XGBoost       | Llama 3.2 3B | vitb16   |     0.452 |       0.437 | produto          |    0.756 |      0.728 |       -0.291 |       -0.363 |       -0.211 |           0 |
| XGBoost       | Gemma 2 9B   | dinov2   |     0.737 |       0.713 | produto          |    0.756 |      0.682 |        0.032 |       -0.045 |        0.112 |           0 |
| XGBoost       | Llama 3.1 8B | dinov2   |     0.663 |       0.656 | produto          |    0.756 |      0.682 |       -0.026 |       -0.102 |        0.070 |           0 |
| XGBoost       | Qwen2.5 7B   | dinov2   |     0.711 |       0.652 | produto          |    0.756 |      0.682 |       -0.030 |       -0.159 |        0.068 |           0 |
| XGBoost       | Llama 3.2 3B | dinov2   |     0.387 |       0.385 | produto          |    0.756 |      0.682 |       -0.297 |       -0.409 |       -0.187 |           0 |
| CatBoost      | Gemma 2 9B   | e3       |     0.737 |       0.690 | ponderada w=0.45 |    0.767 |      0.700 |       -0.009 |       -0.051 |        0.054 |           0 |
| CatBoost      | Llama 3.1 8B | e3       |     0.739 |       0.653 | ponderada w=0.45 |    0.767 |      0.700 |       -0.047 |       -0.092 |       -0.010 |           0 |
| CatBoost      | Qwen2.5 7B   | e3       |     0.748 |       0.685 | ponderada w=0.45 |    0.767 |      0.700 |       -0.015 |       -0.063 |        0.036 |           0 |
| CatBoost      | Llama 3.2 3B | e3       |     0.460 |       0.409 | ponderada w=0.45 |    0.767 |      0.700 |       -0.291 |       -0.360 |       -0.213 |           0 |
| CatBoost      | Gemma 2 9B   | convnext |     0.771 |       0.711 | produto          |    0.793 |      0.742 |       -0.031 |       -0.079 |        0.016 |           0 |
| CatBoost      | Llama 3.1 8B | convnext |     0.721 |       0.674 | produto          |    0.793 |      0.742 |       -0.069 |       -0.126 |       -0.010 |           0 |
| CatBoost      | Qwen2.5 7B   | convnext |     0.728 |       0.726 | produto          |    0.793 |      0.742 |       -0.016 |       -0.073 |        0.043 |           0 |
| CatBoost      | Llama 3.2 3B | convnext |     0.471 |       0.428 | produto          |    0.793 |      0.742 |       -0.315 |       -0.376 |       -0.237 |           0 |
| CatBoost      | Gemma 2 9B   | resnet50 |     0.720 |       0.692 | produto          |    0.752 |      0.682 |        0.010 |       -0.043 |        0.065 |           0 |
| CatBoost      | Llama 3.1 8B | resnet50 |     0.694 |       0.646 | produto          |    0.752 |      0.682 |       -0.035 |       -0.091 |        0.015 |           0 |
| CatBoost      | Qwen2.5 7B   | resnet50 |     0.696 |       0.688 | produto          |    0.752 |      0.682 |        0.007 |       -0.056 |        0.069 |           0 |
| CatBoost      | Llama 3.2 3B | resnet50 |     0.443 |       0.393 | produto          |    0.752 |      0.682 |       -0.289 |       -0.352 |       -0.216 |           0 |
| CatBoost      | Gemma 2 9B   | vitb16   |     0.735 |       0.719 | produto          |    0.752 |      0.733 |       -0.014 |       -0.065 |        0.045 |           0 |
| CatBoost      | Llama 3.1 8B | vitb16   |     0.699 |       0.682 | produto          |    0.752 |      0.733 |       -0.051 |       -0.104 |       -0.003 |           0 |
| CatBoost      | Qwen2.5 7B   | vitb16   |     0.698 |       0.727 | produto          |    0.752 |      0.733 |       -0.006 |       -0.055 |        0.048 |           0 |
| CatBoost      | Llama 3.2 3B | vitb16   |     0.465 |       0.430 | produto          |    0.752 |      0.733 |       -0.303 |       -0.362 |       -0.233 |           0 |
| CatBoost      | Gemma 2 9B   | dinov2   |     0.711 |       0.722 | produto          |    0.747 |      0.755 |       -0.032 |       -0.083 |        0.025 |           0 |
| CatBoost      | Llama 3.1 8B | dinov2   |     0.658 |       0.674 | produto          |    0.747 |      0.755 |       -0.081 |       -0.130 |       -0.026 |           0 |
| CatBoost      | Qwen2.5 7B   | dinov2   |     0.691 |       0.688 | produto          |    0.747 |      0.755 |       -0.066 |       -0.161 |        0.005 |           0 |
| CatBoost      | Llama 3.2 3B | dinov2   |     0.402 |       0.422 | produto          |    0.747 |      0.755 |       -0.333 |       -0.422 |       -0.251 |           0 |
