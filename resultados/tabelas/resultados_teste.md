# Resultados no conjunto de teste (329 imagens, 197 pacientes)

Variantes marcadas com `principal=True` foram escolhidas pela validacao.

## Por imagem

| id | rotulo | principal | acuracia | acuracia_balanceada | macro_f1 | IC95 macro-F1 | auroc_macro |
|---|---|---|---|---|---|---|---|
| E1 | E1 Clinico (RF, base) | True | 0.635 | 0.579 | 0.565 | [0.454; 0.642] | 0.889 |
| E1b | E1b Clinico (RF, estendido)* | True | 0.705 | 0.597 | 0.618 | [0.488; 0.693] | 0.924 |
| E2 | E2 Visual congelado | True | 0.644 | 0.529 | 0.525 | [0.449; 0.607] | 0.874 |
| E3 | E3 Visual fine-tuning | True | 0.708 | 0.641 | 0.642 | [0.533; 0.719] | 0.896 |
| E6 | E6 Fusao intermediaria CNN+metadados | True | 0.790 | 0.726 | 0.689 | [0.597; 0.756] | 0.927 |
| E4-media-e2 | E4 Fusao media (w=0.5) + E2 | False | 0.729 | 0.633 | 0.644 | [0.544; 0.720] | 0.923 |
| E4-ponderada-e2 | E4 Fusao ponderada (w=0.85) + E2 | False | 0.684 | 0.606 | 0.597 | [0.483; 0.674] | 0.908 |
| E4-produto-e2 | E4 Fusao produto + E2 | True | 0.742 | 0.622 | 0.638 | [0.535; 0.716] | 0.928 |
| E4-media-e3 | E4 Fusao media (w=0.5) + E3 | False | 0.799 | 0.715 | 0.724 | [0.605; 0.801] | 0.937 |
| E4-ponderada-e3 | E4 Fusao ponderada (w=0.6) + E3 | True | 0.787 | 0.718 | 0.707 | [0.612; 0.775] | 0.936 |
| E4-produto-e3 | E4 Fusao produto + E3 | False | 0.809 | 0.738 | 0.727 | [0.632; 0.797] | 0.937 |
| E5-P1_direto_e2 | E5 LLM P1_direto_e2 | True | 0.711 | 0.599 | 0.593 | [0.503; 0.681] | - |
| E5-P1_direto_e3 | E5 LLM P1_direto_e3 | True | 0.754 | 0.656 | 0.671 | [0.542; 0.746] | - |
| E5-MoMA_M1_e3 | E5 LLM MoMA_M1_e3 | False | 0.693 | 0.690 | 0.626 | [0.530; 0.692] | - |
| E5-MoMA_M2_e3 | E5 LLM MoMA_M2_e3 | True | 0.711 | 0.648 | 0.627 | [0.528; 0.700] | - |

## F1 por classe (por imagem)

| id | f1_ACK | f1_BCC | f1_MEL | f1_NEV | f1_SCC | f1_SEK |
|---|---|---|---|---|---|---|
| E1 | 0.750 | 0.723 | 0.571 | 0.658 | 0.361 | 0.326 |
| E1b | 0.750 | 0.806 | 0.727 | 0.649 | 0.227 | 0.551 |
| E2 | 0.706 | 0.705 | 0.182 | 0.711 | 0.333 | 0.515 |
| E3 | 0.765 | 0.757 | 0.615 | 0.720 | 0.291 | 0.706 |
| E6 | 0.865 | 0.861 | 0.571 | 0.737 | 0.367 | 0.733 |
| E4-media-e2 | 0.814 | 0.765 | 0.545 | 0.769 | 0.407 | 0.562 |
| E4-ponderada-e2 | 0.785 | 0.771 | 0.571 | 0.667 | 0.400 | 0.390 |
| E4-produto-e2 | 0.836 | 0.798 | 0.545 | 0.718 | 0.423 | 0.508 |
| E4-media-e3 | 0.863 | 0.835 | 0.667 | 0.835 | 0.417 | 0.727 |
| E4-ponderada-e3 | 0.861 | 0.834 | 0.667 | 0.795 | 0.400 | 0.688 |
| E4-produto-e3 | 0.871 | 0.860 | 0.667 | 0.821 | 0.417 | 0.727 |
| E5-P1_direto_e2 | 0.806 | 0.773 | 0.364 | 0.723 | 0.340 | 0.556 |
| E5-P1_direto_e3 | 0.830 | 0.814 | 0.727 | 0.753 | 0.213 | 0.686 |
| E5-MoMA_M1_e3 | 0.804 | 0.732 | 0.600 | 0.734 | 0.321 | 0.565 |
| E5-MoMA_M2_e3 | 0.814 | 0.757 | 0.533 | 0.757 | 0.321 | 0.582 |

## Revocacao por classe (por imagem)

| id | rec_ACK | rec_BCC | rec_MEL | rec_NEV | rec_SCC | rec_SEK |
|---|---|---|---|---|---|---|
| E1 | 0.750 | 0.636 | 0.571 | 0.714 | 0.393 | 0.412 |
| E1b | 0.692 | 0.893 | 0.571 | 0.686 | 0.179 | 0.559 |
| E2 | 0.740 | 0.661 | 0.143 | 0.771 | 0.357 | 0.500 |
| E3 | 0.750 | 0.760 | 0.571 | 0.771 | 0.286 | 0.706 |
| E6 | 0.865 | 0.868 | 0.857 | 0.800 | 0.321 | 0.647 |
| E4-media-e2 | 0.865 | 0.727 | 0.429 | 0.857 | 0.393 | 0.529 |
| E4-ponderada-e2 | 0.808 | 0.711 | 0.571 | 0.714 | 0.393 | 0.441 |
| E4-produto-e2 | 0.885 | 0.785 | 0.429 | 0.800 | 0.393 | 0.441 |
| E4-media-e3 | 0.875 | 0.835 | 0.571 | 0.943 | 0.357 | 0.706 |
| E4-ponderada-e3 | 0.894 | 0.810 | 0.714 | 0.886 | 0.357 | 0.647 |
| E4-produto-e3 | 0.875 | 0.860 | 0.714 | 0.914 | 0.357 | 0.706 |
| E5-P1_direto_e2 | 0.798 | 0.744 | 0.286 | 0.857 | 0.321 | 0.588 |
| E5-P1_direto_e3 | 0.798 | 0.851 | 0.571 | 0.829 | 0.179 | 0.706 |
| E5-MoMA_M1_e3 | 0.750 | 0.678 | 0.857 | 0.829 | 0.321 | 0.706 |
| E5-MoMA_M2_e3 | 0.798 | 0.719 | 0.571 | 0.800 | 0.321 | 0.676 |

## Precisao por classe (por imagem)

| id | prec_ACK | prec_BCC | prec_MEL | prec_NEV | prec_SCC | prec_SEK |
|---|---|---|---|---|---|---|
| E1 | 0.750 | 0.837 | 0.571 | 0.610 | 0.333 | 0.269 |
| E1b | 0.818 | 0.735 | 1.000 | 0.615 | 0.312 | 0.543 |
| E2 | 0.675 | 0.755 | 0.250 | 0.659 | 0.312 | 0.531 |
| E3 | 0.780 | 0.754 | 0.667 | 0.675 | 0.296 | 0.706 |
| E6 | 0.865 | 0.854 | 0.429 | 0.683 | 0.429 | 0.846 |
| E4-media-e2 | 0.769 | 0.807 | 0.750 | 0.698 | 0.423 | 0.600 |
| E4-ponderada-e2 | 0.764 | 0.843 | 0.571 | 0.625 | 0.407 | 0.349 |
| E4-produto-e2 | 0.793 | 0.812 | 0.750 | 0.651 | 0.458 | 0.600 |
| E4-media-e3 | 0.850 | 0.835 | 0.800 | 0.750 | 0.500 | 0.750 |
| E4-ponderada-e3 | 0.830 | 0.860 | 0.625 | 0.721 | 0.455 | 0.733 |
| E4-produto-e3 | 0.867 | 0.860 | 0.625 | 0.744 | 0.500 | 0.750 |
| E5-P1_direto_e2 | 0.814 | 0.804 | 0.500 | 0.625 | 0.360 | 0.526 |
| E5-P1_direto_e3 | 0.865 | 0.780 | 1.000 | 0.690 | 0.263 | 0.667 |
| E5-MoMA_M1_e3 | 0.867 | 0.796 | 0.462 | 0.659 | 0.321 | 0.471 |
| E5-MoMA_M2_e3 | 0.830 | 0.798 | 0.500 | 0.718 | 0.321 | 0.511 |

## Por lesao (279 lesoes; media das probabilidades ou voto majoritario no E5)

| id | acuracia | acuracia_balanceada | macro_f1 | auroc_macro | f1_ACK | f1_BCC | f1_MEL | f1_NEV | f1_SCC | f1_SEK |
|---|---|---|---|---|---|---|---|---|---|---|
| E1 | 0.642 | 0.595 | 0.572 | 0.899 | 0.756 | 0.719 | 0.545 | 0.667 | 0.392 | 0.351 |
| E1b | 0.699 | 0.607 | 0.629 | 0.932 | 0.754 | 0.783 | 0.750 | 0.658 | 0.278 | 0.548 |
| E2 | 0.656 | 0.537 | 0.537 | 0.881 | 0.715 | 0.711 | 0.222 | 0.720 | 0.356 | 0.500 |
| E3 | 0.713 | 0.646 | 0.644 | 0.907 | 0.778 | 0.754 | 0.600 | 0.730 | 0.311 | 0.690 |
| E6 | 0.796 | 0.720 | 0.681 | 0.936 | 0.885 | 0.869 | 0.500 | 0.737 | 0.390 | 0.706 |
| E4-media-e2 | 0.735 | 0.633 | 0.643 | 0.933 | 0.829 | 0.751 | 0.500 | 0.779 | 0.455 | 0.545 |
| E4-ponderada-e2 | 0.685 | 0.620 | 0.602 | 0.918 | 0.796 | 0.751 | 0.545 | 0.676 | 0.435 | 0.412 |
| E4-produto-e2 | 0.753 | 0.632 | 0.647 | 0.939 | 0.859 | 0.791 | 0.500 | 0.737 | 0.465 | 0.528 |
| E4-media-e3 | 0.817 | 0.735 | 0.742 | 0.947 | 0.880 | 0.842 | 0.667 | 0.846 | 0.474 | 0.746 |
| E4-ponderada-e3 | 0.806 | 0.720 | 0.711 | 0.946 | 0.878 | 0.843 | 0.545 | 0.816 | 0.474 | 0.712 |
| E4-produto-e3 | 0.824 | 0.767 | 0.745 | 0.944 | 0.885 | 0.868 | 0.667 | 0.831 | 0.474 | 0.746 |
| E5-P1_direto_e2 | 0.713 | 0.612 | 0.608 | - | 0.809 | 0.754 | 0.444 | 0.732 | 0.350 | 0.557 |
| E5-P1_direto_e3 | 0.756 | 0.660 | 0.676 | - | 0.830 | 0.810 | 0.750 | 0.773 | 0.216 | 0.677 |
| E5-MoMA_M1_e3 | 0.695 | 0.682 | 0.619 | - | 0.811 | 0.709 | 0.533 | 0.753 | 0.318 | 0.587 |
| E5-MoMA_M2_e3 | 0.717 | 0.660 | 0.632 | - | 0.818 | 0.742 | 0.500 | 0.778 | 0.348 | 0.609 |

## Custo computacional

inferencia_ms_img = pipeline completo por imagem (soma dos agentes; no E5 inclui a latencia media da LLM, sem as pausas termicas). treino_s = soma dos treinos dos componentes. gpu_pico_mib = pico do PyTorch no treino/extracao; a LLM ocupa ~5,2 GB adicionais (NVML).

| id | n_modelos | usa_gpu | servicos_externos | inferencia_ms_img | treino_s | gpu_pico_mib | invalidas_llm |
|---|---|---|---|---|---|---|---|
| E1 | 1 | nao | nenhum (execucao local) | 0.269 | 1.102 | - | - |
| E1b | 1 | nao | nenhum (execucao local) | 0.285 | 1.081 | - | - |
| E2 | 2 | sim (extracao) | nenhum (execucao local) | 1.003 | 4.598 | 372.774 | - |
| E3 | 1 | sim | nenhum (execucao local) | 0.704 | 291.256 | 1459.276 | - |
| E6 | 1 | sim | nenhum (execucao local) | 0.705 | 227.452 | 1459.327 | - |
| E4-media-e2 | 3 | sim (agente visual) | nenhum (execucao local) | 1.272 | 5.700 | 372.774 | - |
| E4-ponderada-e2 | 3 | sim (agente visual) | nenhum (execucao local) | 1.272 | 5.700 | 372.774 | - |
| E4-produto-e2 | 3 | sim (agente visual) | nenhum (execucao local) | 1.272 | 5.700 | 372.774 | - |
| E4-media-e3 | 2 | sim (agente visual) | nenhum (execucao local) | 0.973 | 292.358 | 1459.276 | - |
| E4-ponderada-e3 | 2 | sim (agente visual) | nenhum (execucao local) | 0.973 | 292.358 | 1459.276 | - |
| E4-produto-e3 | 2 | sim (agente visual) | nenhum (execucao local) | 0.973 | 292.358 | 1459.276 | - |
| E5-P1_direto_e2 | 4 | sim (CNN e LLM, 1 chamada por caso) | nenhum (execucao local) | 991.778 | 5.700 | 372.774 | 0.000 |
| E5-P1_direto_e3 | 3 | sim (CNN e LLM, 1 chamada por caso) | nenhum (execucao local) | 990.125 | 292.358 | 1459.276 | 0.000 |
| E5-MoMA_M1_e3 | 3 | sim (CNN e LLM, 2 chamadas por caso) | nenhum (execucao local) | 3089.175 | 292.358 | 1459.276 | 0.000 |
| E5-MoMA_M2_e3 | 3 | sim (CNN e LLM, 2 chamadas por caso) | nenhum (execucao local) | 3154.900 | 292.358 | 1459.276 | 0.000 |

## Diferencas pareadas de macro-F1 (bootstrap por paciente)

| comparacao | dif_macro_f1 | ic95_inf | ic95_sup | p_bootstrap_dif<=0 |
|---|---|---|---|---|
| E5-P1_direto_e2 - E1 | 0.029 | -0.059 | 0.120 | 0.260 |
| E5-P1_direto_e2 - E2 | 0.068 | 0.012 | 0.139 | 0.006 |
| E5-P1_direto_e2 - E6 | -0.096 | -0.191 | 0.019 | 0.954 |
| E5-P1_direto_e2 - E4-produto-e2 | -0.045 | -0.106 | 0.015 | 0.923 |
| E5-P1_direto_e3 - E1 | 0.106 | 0.032 | 0.184 | 0.001 |
| E5-P1_direto_e3 - E3 | 0.028 | -0.012 | 0.075 | 0.085 |
| E5-P1_direto_e3 - E6 | -0.019 | -0.129 | 0.080 | 0.639 |
| E5-P1_direto_e3 - E4-ponderada-e3 | -0.037 | -0.118 | 0.038 | 0.847 |
| E5-MoMA_M2_e3 - E1 | 0.063 | -0.003 | 0.130 | 0.030 |
| E5-MoMA_M2_e3 - E3 | -0.015 | -0.066 | 0.032 | 0.702 |
| E5-MoMA_M2_e3 - E6 | -0.062 | -0.146 | 0.014 | 0.938 |
| E5-MoMA_M2_e3 - E4-ponderada-e3 | -0.080 | -0.148 | -0.016 | 0.995 |
| E5-MoMA_M2_e3 - E5-P1_direto_e3 | -0.043 | -0.108 | 0.010 | 0.938 |
| E4-produto-e2 - E1 | 0.074 | 0.013 | 0.145 | 0.007 |
| E4-produto-e2 - E2 | 0.113 | 0.030 | 0.194 | 0.003 |
| E4-produto-e2 - E6 | -0.051 | -0.139 | 0.050 | 0.859 |
| E4-ponderada-e3 - E1 | 0.143 | 0.077 | 0.214 | 0.000 |
| E4-ponderada-e3 - E3 | 0.065 | 0.001 | 0.139 | 0.024 |
| E4-ponderada-e3 - E6 | 0.018 | -0.043 | 0.080 | 0.275 |
| E3 - E2 | 0.117 | 0.016 | 0.205 | 0.008 |

*E1b usa variaveis cuja ausencia so ocorre em lesoes nao biopsiadas (proxy de `biopsed`); apenas complementar.
