# Metodologia experimental: arquitetura multimodal leve (PAD-UFES-20)

Este documento registra as decisões de implementação, o protocolo e as limitações dos experimentos E1–E8 e das análises complementares (A–D, E1c e sensibilidade ao agente clínico). Os resultados numéricos estão em [resultados_experimentos.md](resultados_experimentos.md) e nas tabelas geradas automaticamente em `resultados/tabelas/`.

## 1. Estrutura do projeto

| Pasta | Conteúdo |
|---|---|
| `dados/pad_ufes_20/` | dados originais (não modificados) |
| `resultados/{treino,validacao,teste}.csv` | divisão por paciente já existente (preservada, não refeita) |
| `agentes/` | `comum.py` (métricas, E/S), `agente_clinico.py`, `agente_visual.py`, `estruturacao_textual.py`, `llm_integradora.py` |
| `scripts/` | `e1_agente_clinico.py`, `e2_visual_congelado.py`, `e3_visual_finetuning.py`, `e4_fusao_simples.py`, `e5_llm_integradora.py`, `avaliacao_final.py` |
| `modelos/` | classificadores (`.joblib`), checkpoints (`.pt`), características extraídas (`.npz`), LLM (`llm/*.gguf`) |
| `resultados/predicoes/` | predições por imagem de cada experimento (validação e teste) |
| `resultados/metricas/` | métricas de validação (JSON), históricos, busca de hiperparâmetros; `teste/` com as métricas finais |
| `resultados/llm_brutos/` | respostas brutas da LLM (`.jsonl`), prompts usados, log do servidor |
| `resultados/tabelas/`, `resultados/figuras/` | tabelas (CSV/Markdown) e figuras para o texto |
| `resultados/logs/` | saída de console de cada execução |
| `ferramentas/llama.cpp-b12566/` | binários oficiais do llama.cpp (CUDA 12.4) |
| `documentacao/` | este documento, `ambiente.txt` (versões e hardware) |

Ordem de reprodução (na raiz, com o `.venv` criado a partir de `requirements.txt`):

```
.venv\Scripts\python scripts\e1_agente_clinico.py
.venv\Scripts\python scripts\e2_visual_congelado.py
.venv\Scripts\python scripts\e3_visual_finetuning.py --semente 42
.venv\Scripts\python scripts\e4_fusao_simples.py
bash scripts/e5_selecao_validacao.sh                        (8 variantes do E5 na validação; Git Bash)
.venv\Scripts\python scripts\e5_moma_dois_estagios.py --visual e3 --divisao validacao
.venv\Scripts\python scripts\e6_fusao_intermediaria.py --semente 42   (e 7, 123)
bash scripts/rodar_teste_final.sh                           (E5 e E5-MoMA no teste; sementes 7 e 123 do E3)
.venv\Scripts\python scripts\avaliacao_final.py
.venv\Scripts\python scripts\e3_resumo_sementes.py
.venv\Scripts\python scripts\analise_a_concordancia.py      (análise A)
bash scripts/rodar_e7.sh                                    (E7: 5 backbones, congelado e fine-tuning)
.venv\Scripts\python scripts\e7_resumo.py
bash scripts/rodar_b_llms.sh                                (etapa B: 4 LLMs x 5 agentes visuais)
.venv\Scripts\python scripts\analise_b_grade_llm.py
.venv\Scripts\python scripts\c_fewshot_preparar.py --visual e3   (e --visual convnext)
bash scripts/rodar_c_fewshot.sh                             (etapa C)
.venv\Scripts\python scripts\analise_c_fewshot.py
.venv\Scripts\python scripts\e8_vlm_multimodal.py --divisao validacao   (e --divisao teste)
.venv\Scripts\python scripts\e1c_comparacao_clinico.py
bash scripts/rodar_d_cv.sh                                  (etapa D: validação cruzada)
.venv\Scripts\python scripts\d_cv_analise.py
.venv\Scripts\python scripts\d_cv_figura.py
bash scripts/rodar_sens_clinico.sh                          (sensibilidade ao agente clínico)
.venv\Scripts\python scripts\analise_sens_clinico.py
.venv\Scripts\python scripts\sintese_final.py              (tabela e figura de síntese)
```

Os scripts com LLM iniciam e encerram o `llama-server` automaticamente e podem ser retomados após uma interrupção.

## 2. Dados e unidades de avaliação

- **Divisão preservada**: treino 1.640 imagens / 978 pacientes; validação 329 / 198; teste 329 / 197. Não há sobreposição de pacientes.
- **Correção na contagem de lesões.** O `lesion_id` da PAD-UFES-20 **não é único entre pacientes**: 250 valores de `lesion_id` aparecem em mais de um paciente, e 226 deles com diagnósticos diferentes. A contagem de 1.641 lesões da análise exploratória vem de `lesion_id.nunique()`. Com a chave composta `patient_id + lesion_id` há **1.891 lesões** (treino 1.340, validação 272, teste 279). Os metadados clínicos são idênticos entre as imagens de uma mesma lesão composta. Como as lesões estão aninhadas nos pacientes, a divisão por paciente continua válida.
- **Unidade principal**: imagem (329 no teste). **Unidade secundária**: lesão (279 no teste), em que as probabilidades das imagens da mesma lesão são promediadas e a classe final é o argmax. Na LLM (E5), que não produz probabilidades, a agregação é por voto majoritário.
- **Seleção**: hiperparâmetros, épocas, pesos de fusão e variantes de prompt foram escolhidos **apenas** pelo macro-F1 por imagem na validação. O teste foi usado somente em `avaliacao_final.py`, depois de todas as escolhas.

## 3. E1: agente clínico (Random Forest)

- **Atributos base** (completos): `age` (numérico) e `region`, `itch`, `grew`, `hurt`, `changed`, `bleed`, `elevation` (categóricos, com `UNK` mantido como categoria própria). Codificação one-hot e imputação ficam dentro de um `Pipeline` ajustado só no treino.
- **Nunca usados como atributos**: `diagnostic`, `biopsed`, `patient_id`, `lesion_id`, `img_id`.
- **Uma observação por lesão** no treino (1.340 lesões). Assim, lesões com várias fotos não pesam mais. As predições são feitas por lesão e replicadas para cada imagem.
- Busca em grade (36 combinações: `max_depth`, `min_samples_leaf`, `max_features`, `class_weight`), com 500 árvores e semente 42.
- **Conjunto estendido (E1b, só complementar)**: acrescenta tabagismo, etilismo, ascendência, pesticida, gênero, histórico de câncer, saneamento, Fitzpatrick e diâmetros. **Aviso de validade**: na PAD-UFES-20 a ausência dessas variáveis ocorre **somente em lesões não biopsiadas**. BCC, MEL e SCC (sempre biopsiados) nunca têm ausência, e 804 de 956 imagens não biopsiadas têm ausência. O padrão de ausência funciona, portanto, como substituto do atributo proibido `biopsed`, e o E1b não é usado na arquitetura principal.

## 4. E2/E3: agente visual (EfficientNet-B0, pesos ImageNet-1k do torchvision)

Pré-processamento: conversão para RGB (há imagens RGBA), redimensionamento para 256×256 (as imagens são aproximadamente quadradas), recorte central de 224 na inferência e normalização ImageNet.

- **E2, extrator congelado**: vetor de 1.280 dimensões (pooling global), sem gradiente e sem aumento de dados. O classificador é `StandardScaler` + regressão logística multinomial com `class_weight="balanced"`; o `C` vem de uma grade de 8 valores avaliada na validação.
- **E3, fine-tuning**: nova cabeça `Dropout(0,3) + Linear(1280, 6)`. Treino em duas fases: 2 épocas só na cabeça (lr 1e-3) e depois a rede inteira com AdamW (lr 1e-4 no backbone e 1e-3 na cabeça, weight decay 1e-4), agenda cosseno, até 40 épocas, fp16 misto e lote 32. A perda é entropia cruzada com pesos de classe balanceados, calculados no treino, e suavização de rótulos de 0,05. O aumento de dados usa recorte aleatório redimensionado, espelhamentos, rotação e variação de cor. Early stopping com paciência de 8 épocas sobre o macro-F1 de validação; o melhor checkpoint é salvo. Os hiperparâmetros foram fixados *a priori*, sem busca.
- Sementes fixas (42) e `cudnn.deterministic=True`. Algumas operações de backward na GPU não são estritamente determinísticas, então repetições podem variar levemente. Para medir essa variação, o E3 foi repetido com outras sementes (seção de resultados).
- **Modelo dermatológico pré-treinado (3º experimento opcional)**: não incluído. Os candidatos públicos (por exemplo, modelos treinados em ISIC/HAM10000 ou modelos fundacionais dermatológicos) não documentam com segurança a ausência da PAD-UFES-20 no treino, o que exigiria auditoria de contaminação; além disso, o espaço em disco era limitado. Fica registrado como trabalho futuro.

## 5. Estruturação textual

Implementada em `agentes/estruturacao_textual.py` (formato `v1`). Para cada imagem, o texto contém:
1. Informações clínicas: idade, região anatômica e os seis sintomas (yes/no/unknown). Os sintomas são texto derivado dos **metadados clínicos**, não uma terceira modalidade.
2. Probabilidades do agente clínico, ordenadas.
3. Probabilidades do agente visual, ordenadas.
4. Identificação das seis classes (no prompt de sistema).

Não entram o diagnóstico verdadeiro, `biopsed`, identificadores nem as variáveis estendidas. Há uma verificação automática por asserção. O texto está em inglês porque o Llama 3.1 8B rende mais nesse idioma. Exemplo real (validação):

```
## Clinical information
- Age: 78 years
- Anatomical region: chest
- Itching: yes
- Lesion has grown: yes
- Pain: yes
- Lesion has changed: yes
- Bleeding: yes
- Elevation: yes

## Specialist agent outputs (class probabilities, sorted)
- Clinical agent (Random Forest on clinical data): BCC 0.45, SCC 0.45, SEK 0.05, ACK 0.05, MEL 0.01, NEV 0.01
- Image agent (EfficientNet-B0, fine-tuned on the lesion photograph): NEV 0.34, BCC 0.30, MEL 0.20, ACK 0.12, SEK 0.02, SCC 0.02
```

## 6. E5: LLM integradora

- **Modelo**: Llama 3.1 8B Instruct, GGUF Q4_K_M (bartowski; SHA-256 verificado), executado pelo `llama-server` do llama.cpp (release b12566, CUDA 12.4) com todas as camadas na GPU (`-ngl 99`) e contexto de 4.096 tokens. **Substituição documentada**: o llama.cpp foi usado no lugar do Ollama porque o Ollama não estava instalado e o disco tinha cerca de 9 GB livres. O llama.cpp ocupa ~0,8 GB e permite restringir a saída por gramática JSON. As DLLs CUDA 12 (cudart/cuBLAS) vêm do PyTorch cu126 do `.venv`.
- **Sem fine-tuning.** Prompt de sistema fixo, salvo em `resultados/llm_brutos/<variante>_prompt.json`.
- **Determinismo**: `temperature=0`, `top_k=1`, `seed=42`, um único slot.
- **Saída estruturada**: JSON restrito por JSON Schema (`diagnosis` ∈ {ACK, BCC, MEL, NEV, SCC, SEK}, `confidence`, `justification`). Toda resposta é validada (JSON válido e classe pertencente às seis). Respostas inválidas ou falhas ficam registradas no campo `erro`, recebem `pred="INVALIDA"` e contam como erro. Nunca são substituídas pelo rótulo verdadeiro.
- **CNN e LLM não ficam juntas na GPU**: o E5 lê as predições já salvas dos agentes.
- **Variantes de prompt avaliadas na validação** (escolha pelo macro-F1):
  - `P1_direto`: responde diagnóstico, confiança e justificativa curta.
  - `P2_raciocinio`: justificativa curta antes do diagnóstico.
  - `+_conf` (`--desempenho`): acrescenta a revocação por classe de cada agente **medida na validação**, como indicador de confiabilidade (inspirado no MoMA). Como a mesma validação é usada para escolher a variante, essa estimativa é otimista na validação, mas o teste não é tocado.
- Cada variante é executada com o agente visual E2 e com o E3.

### 6.1 E5-MoMA: integração em dois estágios inspirada no MoMA

Por sugestão do orientador, implementei em `scripts/e5_moma_dois_estagios.py` uma variante que segue a estrutura de agentes do repositório público do MoMA (licença Apache-2.0, `git.doit.wisc.edu/smph-public/dom/uw-icu-data-science-lab-public/moma`).

**O que o MoMA faz (código lido):**
- Especialistas convertem cada modalidade em **texto livre**: Llama 3 8B resume exames laboratoriais e o CXR-LLaVA-v2 gera laudos de raio-X.
- Um **agregador** zero-shot (Llama-3.1-8B-Instruct, bf16) escreve um resumo unificado. O prompt é estruturado em *Role / Objective / Task Instructions / Compose a Unified Summary* e usa até 512 tokens.
- Um **preditor** classifica a partir apenas desse resumo. Ele é um Llama-3.1-8B base com **LoRA** em 8 bits (`AutoModelForSequenceClassification`, r=32, entropia cruzada ponderada) e é o único componente ajustado.
- Nenhuma probabilidade numérica circula entre os agentes.
- Pontos observados no código publicado: o conjunto *tune* entra no treino e também é usado para early stopping; a AUROC de teste é calculada sobre rótulos duros (argmax); o código supõe várias GPUs e modelos em bf16 (~16 GB).

**Adaptação neste TCC:**
- **Agregador**: mesma estrutura de prompt, adaptada à dermatologia. Recebe o mesmo texto estruturado do E5 (seção 5) e produz um parágrafo de no máximo 150 palavras (`max_tokens` = 512, como no MoMA).
- **Preditor zero-shot**, sem LoRA para respeitar o escopo aprovado, com saída em JSON restrita às seis classes:
  - M1: lê **somente** o resumo, como no MoMA;
  - M2: lê o resumo mais o texto estruturado original.
- A versão v1 do prompt do agregador gerava as quatro seções por extenso e era truncada em 320 tokens. O problema apareceu no teste de 5 casos da validação. A v2 pede só o resumo final e não teve truncamento. Os arquivos da v1 estão em `resultados/llm_brutos/arquivo_moma_prompt_v1_truncado/` e não entram em nenhuma comparação.
- **Diferença principal em relação ao MoMA**: o preditor não é treinado. Um preditor com LoRA exigiria gerar resumos para todo o treino e fazer fine-tuning da LLM, o que está fora do escopo aprovado e fica como trabalho futuro.

### 6.2 Seleção de prompt do E5 (validação, 329 imagens)

| Variante | Visual | Macro-F1 val | Inválidas |
|---|---|---:|---:|
| P1_direto | E3 | **0,689** | 0 |
| P1_direto + confiabilidade | E3 | 0,441 | 0 |
| P2_raciocínio | E3 | 0,616 | 0 |
| P2_raciocínio + confiabilidade | E3 | 0,581 | 0 |
| P1_direto | E2 | **0,610** | 0 |
| P1_direto + confiabilidade | E2 | 0,232 | 0 |
| P2_raciocínio | E2 | 0,580 | 0 |
| P2_raciocínio + confiabilidade | E2 | 0,542 | 0 |

A **P1_direto** foi escolhida para os dois agentes visuais. Incluir a revocação por classe dos agentes ("confiabilidade") prejudicou fortemente o desempenho por **ancoragem**: o modelo se fixa no maior valor de revocação (NEV 0,94 no agente clínico) e prevê NEV em excesso, com 254 de 329 predições na validação com E2 contra 35 casos reais. As justificativas citam esse número explicitamente. Pedir raciocínio antes da resposta (P2) também piorou.

Nas 2.632 consultas, a gramática JSON produziu **0 respostas inválidas**. Houve 30 falhas de infraestrutura (servidor inacessível por causa de um desligamento da máquina por superaquecimento). Elas foram reprocessadas e registradas em `resultados/llm_brutos/falhas_infraestrutura.log`.

### 6.3 Proteção térmica

Depois que o computador desligou por superaquecimento durante o E5, adicionei `agentes/termico.py`, que lê a temperatura da GPU via NVML antes de cada requisição ou lote de treino. A partir de 72 °C ele pausa até a GPU voltar a 62 °C. Também há 0,5 s de pausa entre requisições e resfriamento até 55 °C entre execuções. A latência reportada da LLM **exclui** essas pausas (mede só a requisição). O tempo de treino do E3 em novas execuções inclui eventuais pausas, que ficam registradas no JSON.

## 7. E4: fusão simples (sem LLM)

`p = w·p_clínico + (1−w)·p_visual`: média simples (w = 0,5, sem parâmetro), média ponderada (w ∈ {0; 0,05; …; 1} escolhido na validação) e produto normalizado. As três regras são aplicadas com o E2 e com o E3. As probabilidades de validação do E3 vêm da época escolhida por early stopping nessa mesma validação, o que pode favorecer levemente o peso visual.

## 7.1 E6: referência multimodal tradicional (fusão intermediária)

Este experimento foi incluído para atender ao objetivo específico do TCC 1 de comparar com uma "abordagem multimodal mais complexa ou consolidada na literatura". É a abordagem usual na PAD-UFES-20 (concatenação de características da imagem com metadados, como em Pacheco e Krohling, 2020).

- **Arquitetura**: EfficientNet-B0 (ImageNet) com 1.280 características, concatenadas a um MLP(metadados → 64) e seguidas de `Dropout(0,3) + Linear(6)`. A rede é treinada de ponta a ponta.
- **Metadados**: os mesmos atributos base do E1. `StandardScaler` em `age` e one-hot nas variáveis categóricas, ajustados só no treino.
- **Receita**: idêntica à do E3 e fixada *a priori*. Aquecimento de 2 épocas nas camadas novas, depois a rede inteira com early stopping pelo macro-F1 de validação. Unidade de treino: imagem.
- **Arquivos**: `agentes/agente_multimodal.py` e `scripts/e6_fusao_intermediaria.py`.

O E3 e o E6 foram repetidos com as sementes 42, 7 e 123 para estimar a variabilidade (`scripts/e3_resumo_sementes.py`). As tabelas principais usam a semente 42, a mesma das predições que alimentam o E4 e o E5.

## 8. Avaliação

Acurácia, acurácia balanceada, precisão/revocação/F1 por classe, macro-F1 (métrica principal), F1 ponderado, matriz de confusão e AUROC macro one-vs-rest (só para métodos com probabilidades; não se aplica ao E5 nem ao E8). Há IC 95% por bootstrap com **reamostragem por paciente** (2.000 réplicas) e diferenças pareadas de macro-F1 entre métodos. Também são medidos os tempos de treino e de inferência e o pico de memória da GPU (PyTorch) ou a VRAM ocupada pelo `llama-server` (NVML).

## 9. E7: comparação de backbones visuais

- **Objetivo**: verificar se a conclusão depende da EfficientNet-B0 e escolher o agente visual com base em evidência.
- **Backbones** (`agentes/backbones.py`), todos com pesos públicos, entrada 224×224 e normalização ImageNet:
  - EfficientNet-B0 (torchvision, ImageNet-1k V1);
  - ResNet-50 (torchvision, V2);
  - ConvNeXt-Tiny (torchvision, V1);
  - ViT-B/16 (torchvision, V1, supervisionado);
  - DINOv2 ViT-S/14 (timm, `vit_small_patch14_dinov2.lvd142m`, auto-supervisionado, pesos safetensors).
- O carregamento via `torch.hub` foi evitado, e os pesos vêm do Hugging Face pelo timm. Nenhum desses modelos foi treinado com a PAD-UFES-20.
- **Duas estratégias por backbone**, com receitas idênticas às do E2 e do E3:
  - **congelado**: extração de características, `StandardScaler` e regressão logística balanceada, com `C` escolhido na validação. A grade foi estendida para baixo (3e-5 e 1e-4) porque o ótimo do ResNet-50 caiu no limite; a extensão não altera o E2;
  - **fine-tuning**: 2 épocas de aquecimento, AdamW, agenda cosseno, fp16 e early stopping com paciência de 8 pelo macro-F1 de validação.
- **Parâmetros por família, fixados a priori e sem busca**: lr do backbone de 1e-4 para CNNs e de 2e-5 para transformers (convenção usual de fine-tuning de ViT). O ViT-B usa lote físico 16 com acumulação 2 (lote efetivo 32), por limite de memória.
- Sementes 42, 7 e 123 no fine-tuning. A semente 42 alimenta a fusão e as LLMs, como no E3.
- A E4 foi recalculada para cada agente visual, com a regra escolhida na validação (`scripts/e4_fusao_simples.py`).
- Uma execução do ConvNeXt (s42) foi repetida porque o tempo medido ficou contaminado por um processo concorrente. O resultado foi idêntico (0,677), e os arquivos substituídos estão em `resultados/arquivo_substituidos_e7/`.

## 10. Etapa B: grade de LLMs integradoras

- **LLMs** (GGUF Q4_K_M, llama.cpp, mesmo servidor, prompt P1_direto fixo, temperatura 0, `top_k` 1, semente 42, JSON restrito). Os SHA-256 estão em `ambiente.txt`:
  - Llama 3.1 8B Instruct (o do E5);
  - Qwen2.5 7B Instruct;
  - Gemma 2 9B it (contexto de 2.048 tokens, o máximo suportado pelo modelo; o prompt zero-shot cabe com folga);
  - Llama 3.2 3B Instruct (limite inferior de tamanho).
- **Fatorial completo**: 4 LLMs × 5 agentes visuais com fine-tuning (s42) × validação e teste, sempre com o RF do E1. Nada é escolhido no teste; todas as combinações são relatadas.
- **Referência** para cada agente visual: a E4 com a regra escolhida na validação para aquele agente.
- **Robustez do prompt**: o P2_raciocínio foi reavaliado com as quatro LLMs na validação (agente visual E3). Ele iria ao teste só onde superasse o P1, o que aconteceu apenas com o Llama 3B.
- O texto do caso traz o nome correto do agente visual. O prompt de sistema continua descrevendo o agente de imagem como "convolutional neural network", mantido idêntico por comparabilidade.

## 11. Etapa C: prompt few-shot

- **k = 6 exemplos fixos**, um por classe, sorteados do treino (semente 42): uma lesão de cada classe e uma imagem dessa lesão. Não houve escolha manual.
- **Probabilidades fora da amostra nos exemplos**: um RF e um agente visual novos (mesma receita, semente 4242) foram treinados sem os 6 pacientes dos exemplos (`scripts/c_fewshot_preparar.py`). Assim, as probabilidades mostradas não são as de treino, que seriam superconfiantes.
- Os exemplos entram como pares de turnos usuário → assistente (caso no formato v1 → JSON com o diagnóstico confirmado).
- **Escopo**: Gemma 2 9B, Qwen2.5 7B e Llama 3.1 8B × agentes visuais E3 e ConvNeXt.
- **Regra de decisão fixada a priori**: o few-shot vai ao teste somente nas combinações em que supera o zero-shot na validação. A decisão está registrada em `resultados/fewshot/decisao_teste.txt`.

## 12. E8: modelo de visão e linguagem (VLM) zero-shot

- **Modelo**: Qwen2.5-VL-7B-Instruct, GGUF Q4_K_M com projetor de visão (`mmproj`) f16, ~6 GB de VRAM, servido pelo mesmo `llama-server` com `--mmproj`.
- **Entrada**: a foto em RGB, redimensionada para 448×448 (~256 tokens visuais) e enviada em PNG base64, mais o bloco clínico do formato v1. **Sem** agentes e **sem** probabilidades.
- Mesmo esquema JSON, temperatura 0 e configuração única (`scripts/e8_vlm_multimodal.py`).
- **Descarte do MedGemma e do MedSigLIP por contaminação**: o relatório técnico (arXiv 2507.05201, Sec. 2.1.1, Tabela 1) lista a PAD-UFES-20, com 2.047 imagens, no treino do codificador de visão e no pré-treino. Sem divisão oficial da base, as imagens do nosso teste podem ter sido vistas.

## 13. E1c: escolha do modelo do agente clínico

- **Modelos**: regressão logística, Random Forest, XGBoost, LightGBM, CatBoost e HistGradientBoosting (`scripts/e1c_comparacao_clinico.py`).
- **Protocolo**: o mesmo do E1, com as mesmas 8 variáveis, uma linha por lesão, pesos balanceados e uma grade pequena por modelo escolhida na validação. O teste foi avaliado uma vez.
- Versões: xgboost 2.1.4, lightgbm 4.6.0 e catboost 1.2.8.
- O RF foi mantido na arquitetura principal porque nenhum modelo difere significativamente dele.

## 14. Etapa D: validação cruzada por paciente

- **Análise complementar**: a divisão original continua sendo a avaliação principal e não foi alterada.
- **Partições**: 5 por paciente (`StratifiedGroupKFold`, `shuffle`, semente 42) sobre as 2.298 imagens. Cada imagem é predita uma vez, fora da amostra (`resultados/cv/folds.csv`).
- **Validação interna**: em cada partição, ~15% dos pacientes de treino (primeira dobra de um `StratifiedGroupKFold` com 7 dobras), usados só para early stopping e para o peso da fusão ponderada.
- **Configurações fixadas antes, sem nova busca**:
  - RF com os hiperparâmetros do E1;
  - EfficientNet-B0 e ConvNeXt-Tiny com a receita de fine-tuning (semente 1000 + partição);
  - fusões E4 (média, produto, ponderada);
  - Gemma 2 9B + ConvNeXt (a melhor combinação com LLM na validação da etapa B) e Llama 3.1 8B + EfficientNet (o pipeline original do E5), ambos com P1_direto.
- **Métricas**: macro-F1 agregado sobre as 2.298 predições, com IC por bootstrap por paciente e diferenças pareadas, além da média ± dp por partição.
- **Interrupção**: o reinício do Windows Update (22/11, 04:29) interrompeu a partição 1, que foi refeita do início.

## 15. Sensibilidade ao agente clínico

- **Grade**: a da etapa B foi repetida trocando o RF pelo XGBoost e pelo CatBoost do E1c. São 4 LLMs × 5 agentes visuais × 2 agentes clínicos × validação e teste, num total de 80 execuções, todas com P1_direto (`scripts/rodar_sens_clinico.sh`, opção `--clinico` de `scripts/e5_llm_integradora.py`).
- **Referência**: para cada agente clínico, a E4 foi recalculada com esse mesmo agente e com a regra escolhida na validação.
- **Comparação**: diferença LLM − E4 no teste, por bootstrap pareado por paciente (`scripts/analise_sens_clinico.py`).
- O prompt e o formato textual não mudam; o texto continua nomeando o agente clínico como "Random Forest".

## 16. Limitações

- **MEL tem 7 imagens no teste e 8 na validação**: o F1 de MEL tem variância muito alta (cada acerto ou erro muda o F1 em ~0,1) e não sustenta conclusões isoladas.
- A validação (329 imagens) é usada para early stopping, escolha de pesos de fusão e escolha do prompt. As métricas de validação desses métodos são otimistas; só as de teste são estimativas não enviesadas.
- A avaliação principal usa uma única divisão treino/validação/teste. A validação cruzada por paciente (seção 14) cobre só os métodos principais.
- A quantização Q4_K_M pode reduzir levemente a qualidade das LLMs em relação aos modelos em precisão plena.
- A justificativa textual da LLM não foi avaliada clinicamente.
