# Analise A - concordancia entre agentes e comportamento da LLM

Agentes: E1 (clinico) e E3 (visual, semente 42). Fusao: E4 ponderada (w=0,6). LLM: E5 P1_direto e E5-MoMA M2 (ambos com E3).


## Validacao (329 imagens)

### Categorias de concordancia entre agentes (argmax)

| categoria                   |   n |   pct |   acerto_fusao |   acerto_E5 |   acerto_E5-MoMA |   E5_segue_clin |   E5_segue_vis |   E5_outra |
|:----------------------------|----:|------:|---------------:|------------:|-----------------:|----------------:|---------------:|-----------:|
| concordam, certos           | 173 |  0.53 |           1.00 |        1.00 |             0.98 |            1.00 |           1.00 |       0.00 |
| concordam, errados          |  15 |  0.05 |           0.00 |        0.00 |             0.00 |            1.00 |           1.00 |       0.00 |
| discordam, so clinico certo |  56 |  0.17 |           0.80 |        0.38 |             0.54 |            0.38 |           0.59 |       0.04 |
| discordam, so visual certo  |  60 |  0.18 |           0.82 |        0.93 |             0.77 |            0.05 |           0.93 |       0.02 |
| discordam, ambos errados    |  25 |  0.08 |           0.04 |        0.00 |             0.00 |            0.08 |           0.92 |       0.00 |


Quando os agentes discordam (141 imagens): o agente mais confiante acerta 0.62; a LLM (E5) segue o mais confiante em 0.83, o E5-MoMA em 0.74 e a fusao em 0.82.


Nas discordancias, fracao de respostas iguais ao agente visual / ao agente clinico: fusao 0.56 / 0.41; E5 0.79 / 0.18; E5-MoMA 0.62 / 0.35.


Concordancia da resposta da LLM com o argmax da media simples das probabilidades: E5 0.93, E5-MoMA 0.88; com a fusao ponderada: E5 0.88, E5-MoMA 0.85.


### Acertos discordantes (teste de McNemar exato)

| A       | B     |   A_certo_B_errado |   A_errado_B_certo |   p_mcnemar_exato |
|:--------|:------|-------------------:|-------------------:|------------------:|
| E5      | fusao |                  8 |                 26 |             0.003 |
| E5      | vis   |                 21 |                  4 |             0.001 |
| E5      | clin  |                 56 |                 35 |             0.035 |
| E5-MoMA | E5    |                 12 |                 17 |             0.458 |
| E5-MoMA | fusao |                  8 |                 31 |             0.000 |


### Confianca declarada pela LLM

| metodo   |   conf_media_acertos |   conf_media_erros |   auroc_conf_vs_acerto |   n_valores_distintos_conf |
|:---------|---------------------:|-------------------:|-----------------------:|---------------------------:|
| E5       |                0.822 |              0.746 |                  0.669 |                         63 |
| E5-MoMA  |                0.746 |              0.582 |                  0.747 |                         92 |


### Imagens com SCC verdadeiro: classe predita por metodo

|     |   clin |   vis |   fusao |   E5 |   E5-MoMA |
|:----|-------:|------:|--------:|-----:|----------:|
| ACK |      3 |     7 |       5 |    6 |         6 |
| BCC |     10 |    10 |      12 |   11 |        11 |
| MEL |      1 |     0 |       0 |    0 |         0 |
| NEV |      1 |     0 |       0 |    0 |         0 |
| SCC |      4 |    10 |       9 |   10 |         6 |
| SEK |      8 |     0 |       1 |    0 |         4 |



## Teste (329 imagens)

### Categorias de concordancia entre agentes (argmax)

| categoria                   |   n |   pct |   acerto_fusao |   acerto_E5 |   acerto_E5-MoMA |   E5_segue_clin |   E5_segue_vis |   E5_outra |
|:----------------------------|----:|------:|---------------:|------------:|-----------------:|----------------:|---------------:|-----------:|
| concordam, certos           | 160 |  0.49 |           1.00 |        0.99 |             0.96 |            0.99 |           0.99 |       0.01 |
| concordam, errados          |  22 |  0.07 |           0.00 |        0.05 |             0.00 |            0.95 |           0.95 |       0.05 |
| discordam, so clinico certo |  49 |  0.15 |           0.78 |        0.39 |             0.55 |            0.39 |           0.57 |       0.04 |
| discordam, so visual certo  |  73 |  0.22 |           0.78 |        0.93 |             0.71 |            0.07 |           0.93 |       0.00 |
| discordam, ambos errados    |  25 |  0.08 |           0.16 |        0.08 |             0.04 |            0.16 |           0.76 |       0.08 |


Quando os agentes discordam (147 imagens): o agente mais confiante acerta 0.68; a LLM (E5) segue o mais confiante em 0.77, o E5-MoMA em 0.71 e a fusao em 0.84.


Nas discordancias, fracao de respostas iguais ao agente visual / ao agente clinico: fusao 0.53 / 0.44; E5 0.78 / 0.19; E5-MoMA 0.63 / 0.35.


Concordancia da resposta da LLM com o argmax da media simples das probabilidades: E5 0.90, E5-MoMA 0.84; com a fusao ponderada: E5 0.84, E5-MoMA 0.83.


### Acertos discordantes (teste de McNemar exato)

| A       | B     |   A_certo_B_errado |   A_errado_B_certo |   p_mcnemar_exato |
|:--------|:------|-------------------:|-------------------:|------------------:|
| E5      | fusao |                 16 |                 27 |             0.126 |
| E5      | vis   |                 22 |                  7 |             0.008 |
| E5      | clin  |                 71 |                 32 |             0.000 |
| E5-MoMA | E5    |                 16 |                 30 |             0.054 |
| E5-MoMA | fusao |                 11 |                 36 |             0.000 |


### Confianca declarada pela LLM

| metodo   |   conf_media_acertos |   conf_media_erros |   auroc_conf_vs_acerto |   n_valores_distintos_conf |
|:---------|---------------------:|-------------------:|-----------------------:|---------------------------:|
| E5       |                0.833 |              0.752 |                  0.684 |                         58 |
| E5-MoMA  |                0.764 |              0.588 |                  0.759 |                         87 |


### Imagens com SCC verdadeiro: classe predita por metodo

|     |   clin |   vis |   fusao |   E5 |   E5-MoMA |
|:----|-------:|------:|--------:|-----:|----------:|
| ACK |      6 |     2 |       6 |    4 |         3 |
| BCC |      7 |    14 |       9 |   16 |        13 |
| MEL |      1 |     1 |       2 |    0 |         1 |
| NEV |      1 |     1 |       0 |    1 |         0 |
| SCC |     11 |     8 |      10 |    5 |         9 |
| SEK |      2 |     2 |       1 |    2 |         2 |

