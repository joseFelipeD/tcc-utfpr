# Sintese: LLM integradora x fusao simples (E4)

## Divisao original (teste, 329 imagens): 5 agentes visuais x 3 agentes clinicos por LLM

| LLM          |   combinacoes |   dif_media |   dif_min |   dif_max |   llm_sig_melhor |   llm_sig_pior |   llm_teste_medio |
|:-------------|--------------:|------------:|----------:|----------:|-----------------:|---------------:|------------------:|
| Gemma 2 9B   |            15 |      -0.002 |    -0.051 |     0.06  |                1 |              0 |             0.71  |
| Qwen2.5 7B   |            15 |      -0.023 |    -0.115 |     0.07  |                0 |              2 |             0.69  |
| Llama 3.1 8B |            15 |      -0.047 |    -0.107 |     0.016 |                0 |              7 |             0.666 |
| Llama 3.2 3B |            15 |      -0.297 |    -0.349 |    -0.251 |                0 |             15 |             0.416 |


## Validacao cruzada por paciente (2.298 imagens; ver d_cv.md para os IC das diferencas)

| Metodo | Macro-F1 agregado |
|---|---:|
| e4_produto_convnext | 0.704 |
| e4_media_convnext | 0.700 |
| llm_gemma2_9b_convnext | 0.693 |
| e4_produto_effnet | 0.692 |
| e4_media_effnet | 0.674 |
| e4_ponderada_convnext | 0.669 |
| e4_ponderada_effnet | 0.666 |
| llm_llama31_8b_effnet | 0.637 |
| convnext | 0.633 |
| effnet | 0.594 |
| clinico | 0.573 |
