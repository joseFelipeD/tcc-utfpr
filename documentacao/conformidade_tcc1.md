# Conformidade com o projeto aprovado (TCC 1)

Fonte: `documentacao/referencias/TCC1_projeto_aprovado.pdf`, com 15 páginas, relido por completo em 23/11/2026.

## 1. Objetivos específicos

| Objetivo do TCC 1 | Status | Onde está |
|---|---|---|
| Identificar trabalhos correlatos | Feito no TCC 1; o MoMA foi usado como base | Texto e análise do código do MoMA (metodologia, seção 6.1) |
| Selecionar uma base multimodal adequada | Feito: PAD-UFES-20 | Ver o desvio D1 |
| Análise exploratória e pré-processamento (classes, ausentes, padronização) | Feito, com duas correções de dados (lesões e vazamento de `biopsed`) | Metodologia, seções 2–3 |
| Implementar o protótipo leve combinando as saídas dos especialistas | Feito: agentes, texto estruturado e LLM (E5) | Metodologia, seções 3–6 |
| Avaliar com métricas adequadas, comparando com unimodais e multimodais mais pesados | Feito: unimodais E1–E3; multimodais E4, E6 e E8 (VLM de 7B) | Resultados, seções 1–15 |

## 2. Metodologia prevista

| Previsto no TCC 1 | Executado | Situação |
|---|---|---|
| Python, Pandas, NumPy, scikit-learn | Sim, além de PyTorch e llama.cpp | Conforme |
| Investigar **inicialmente** a família MIMIC | PAD-UFES-20 | **D1** |
| Agente especialista por modalidade, a partir de modelo pré-existente | EfficientNet-B0 pré-treinada (ImageNet) com fine-tuning, e outros 4 backbones | Conforme |
| CheXNet, "caso a base envolva radiografias de tórax" | Não se aplica (dermatologia) | Conforme; previsto como condicional |
| Dados tabulares: regressão logística, RF, XGBoost, LightGBM ou CatBoost | Todos comparados (E1c); RF adotado | Conforme |
| Texto ou sintomas: BioBERT/ClinicalBERT | Sintomas organizados em campos padronizados, sem modelo de PLN | **D2** |
| Saídas convertidas em texto estruturado (achados, probabilidades, sintomas) | Sim (formato v1) | Conforme |
| Pré-processamento: redimensionamento, normalização, ausentes | Sim | Conforme |
| LLM integradora produz a análise final | Sim: 4 LLMs locais, mais a variante MoMA | Conforme |
| Comparar com unimodais e com uma abordagem multimodal consolidada | E1–E3 contra E4 e E6 (fusão intermediária, como em Pacheco e Krohling, 2020) | Conforme |
| Métricas: acurácia, precisão, revocação, F1, AUC-ROC | Todas, mais macro-F1 e acurácia balanceada | Conforme |
| Custo: número de modelos, GPU, tempo de inferência, serviços externos | Todos (tabela de custo e colunas na avaliação final) | Conforme |
| "Sem assumir previamente que a arquitetura proposta terá desempenho superior" | O resultado (LLM empata com a fusão simples) é uma resposta legítima | Conforme |

## 3. Desvios a declarar no TCC 2

- **D1. Base de dados.** O TCC 1 previa investigar *inicialmente* a família MIMIC, deixando a escolha final em aberto ("a seleção da base específica será feita a partir da compatibilidade"). A escolha da PAD-UFES-20 está dentro do previsto, mas precisa de justificativa no texto. Ela é pública, tem acesso imediato, reúne imagem e dados clínicos do mesmo paciente e roda numa GPU de 8 GB. A MIMIC exige credenciamento e tem volume muito maior. *Se a decisão foi tomada com o orientador, vale citar isso.*
- **D2. Modalidade textual.** O objetivo geral cita "registros textuais clínicos", e a metodologia prevê BioBERT/ClinicalBERT. A PAD-UFES-20 **não tem texto clínico livre**: os sintomas são campos estruturados (sim/não). Por isso:
  - não havia texto para um modelo de PLN processar;
  - os sintomas entraram como texto padronizado na entrada da LLM, que é a alternativa prevista no próprio TCC 1 ("os dados serão organizados em campos padronizados para posterior composição da entrada textual da LLM");
  - o protótipo é **bimodal** (imagem e dados clínicos estruturados), não trimodal.

  Esse é o desvio mais relevante e deve aparecer claramente nas limitações, junto com a extensão para texto livre como trabalho futuro.
- **D3. Agentes "pré-existentes".** O TCC 1 fala em agentes "implementados a partir de modelos pré-existentes". Os agentes usam modelos pré-treinados, mas foram **ajustados à base**: fine-tuning da CNN e treino do RF. Isso é coerente com o próprio TCC 1, que prevê o treino de modelos tabulares. Um modelo dermatológico pronto não foi usado por risco de contaminação, e o MedGemma tem contaminação confirmada.
- **D4. Ferramentas.** As LLMs rodam no llama.cpp. O TCC 1 não fixa nenhuma ferramenta nem nenhuma LLM, então não há desvio formal; apenas registrar a escolha.
- **D5. Variante MoMA sem LoRA.** O preditor é zero-shot. O TCC 1 não prevê fine-tuning de LLM, então isso está dentro do escopo.

## 4. Além do previsto

As seguintes análises reforçam o objetivo de avaliação e não mudam a proposta:
- E7: 5 backbones visuais;
- etapa B: 4 LLMs;
- etapa C: few-shot;
- etapa D: validação cruzada por paciente;
- sensibilidade ao agente clínico;
- E8: VLM, que atende ao "multimodais mais pesados".

## 5. Cronograma

- O TCC 1 previa 19 semanas, de julho ao fim de novembro de 2026: preparação, implementação e experimentação, e depois análise e escrita.
- A implementação e os experimentos estão concluídos, e a etapa atual é a escrita, como previsto no último bloco.
