# Resultados experimentais: PAD-UFES-20, seis classes

Todos os números abaixo vêm de execuções reais. As fontes são `resultados/tabelas/resultados_teste.md` e os CSVs gerados por `scripts/avaliacao_final.py`.

- **Conjunto de teste**: 329 imagens, 279 lesões, 197 pacientes. Ele não foi usado em nenhuma escolha.
- **Unidade principal**: imagem. **Métrica principal**: macro-F1.
- **IC 95%**: bootstrap com reamostragem por paciente, 2.000 réplicas.
- Detalhes do protocolo em [metodologia_experimentos.md](metodologia_experimentos.md).

## 1. Tabela principal (teste, por imagem)

Para o E4 e o E5, a variante mostrada é a escolhida **na validação**.

| Exp. | Descrição | Acurácia | Acur. balanc. | Macro-F1 [IC 95%] | AUROC macro |
|---|---|---:|---:|---:|---:|
| E1 | Clínico (Random Forest, 8 variáveis) | 0,635 | 0,579 | 0,565 [0,454; 0,642] | 0,889 |
| E2 | Visual, EfficientNet-B0 congelada + reg. logística | 0,644 | 0,529 | 0,525 [0,449; 0,607] | 0,874 |
| E3 | Visual, EfficientNet-B0 com fine-tuning | 0,708 | 0,641 | 0,642 [0,533; 0,719] | 0,896 |
| E4 | Fusão ponderada E1+E3 (w_clín = 0,6, escolhido na val.) | 0,787 | 0,718 | **0,707** [0,612; 0,775] | 0,936 |
| E4 | Fusão produto E1+E2 (escolhida na val.) | 0,742 | 0,622 | 0,638 [0,535; 0,716] | 0,928 |
| E5 | LLM integradora, E1+E3 (prompt P1_direto) | 0,754 | 0,656 | 0,671 [0,542; 0,746] | não se aplica |
| E5 | LLM integradora, E1+E2 (prompt P1_direto) | 0,711 | 0,599 | 0,593 [0,503; 0,681] | não se aplica |
| E5-MoMA | Agregador + preditor zero-shot, E1+E3 (M2) | 0,711 | 0,648 | 0,627 [0,528; 0,700] | não se aplica |
| E6 | Fusão intermediária CNN + metadados (ponta a ponta) | 0,790 | 0,726 | 0,689 [0,597; 0,756] | 0,927 |
| E1b* | Clínico estendido (complementar) | 0,705 | 0,597 | 0,618 [0,488; 0,693] | 0,924 |

\* E1b usa variáveis cuja ausência ocorre só em lesões não biopsiadas, o que funciona como proxy do rótulo `biopsed`. Ele não entra nas conclusões.

As outras regras do E4, não escolhidas na validação, tiveram no teste: média E1+E3 0,724, produto E1+E3 0,727, média E1+E2 0,644 e ponderada E1+E2 0,597. Elas são reportadas por transparência, mas **não** substituem a variante escolhida a priori.

## 2. Comparações pareadas (bootstrap por paciente, diferença de macro-F1 no teste)

| Comparação | Δ macro-F1 | IC 95% | P(Δ ≤ 0) |
|---|---:|---:|---:|
| E3 − E2 (fine-tuning × congelado) | +0,117 | [0,016; 0,205] | 0,008 |
| E4 (E1+E3) − E3 | +0,065 | [0,001; 0,139] | 0,024 |
| E4 (E1+E3) − E1 | +0,143 | [0,077; 0,214] | <0,001 |
| E4 (E1+E3) − E6 | +0,018 | [−0,043; 0,080] | 0,275 |
| E5 (E1+E3) − E1 | +0,106 | [0,032; 0,184] | 0,001 |
| E5 (E1+E3) − E3 | +0,028 | [−0,012; 0,075] | 0,085 |
| E5 (E1+E3) − E4 (E1+E3) | −0,037 | [−0,118; 0,038] | 0,847 |
| E5 (E1+E3) − E6 | −0,019 | [−0,129; 0,080] | 0,639 |
| E5-MoMA − E5 (1 estágio) | −0,043 | [−0,108; 0,010] | 0,938 |
| E5-MoMA − E4 (E1+E3) | −0,080 | [−0,148; −0,016] | 0,995 |
| E5 (E1+E2) − E2 | +0,068 | [0,012; 0,139] | 0,006 |
| E5 (E1+E2) − E4 (E1+E2) | −0,045 | [−0,106; 0,015] | 0,923 |

## 3. Principais achados

1. **A combinação das modalidades melhora a classificação.** Todas as formas de integração com o agente visual de fine-tuning superam os agentes isolados em macro-F1: E4 0,707, E6 0,689, E5 0,671 e E5-MoMA 0,627, contra E3 0,642 e E1 0,565. Exceção: o E5-MoMA fica abaixo do E3. A fusão simples supera os dois agentes isolados com IC que exclui zero.
2. **A LLM integradora funciona, mas não supera a fusão simples.** O E5 é significativamente melhor que o agente clínico isolado (+0,106) e numericamente melhor que o agente visual (+0,028, IC inclui zero). Fica abaixo da fusão ponderada (−0,037) e da fusão intermediária E6 (−0,019), sem diferença significativa nos dois casos. Não há evidência de que a LLM acrescente valor preditivo além de uma média ponderada das probabilidades.
3. **Custo**: a LLM multiplica o tempo de inferência por cerca de 1.000. São ~1,0 s por imagem no E5 contra ~1 ms no E4, mais ~5,2 GB de VRAM para o Llama 3.1 8B Q4_K_M. Como vantagem, ela produz uma justificativa textual para cada caso, que não foi avaliada clinicamente.
4. **A versão em dois estágios no estilo MoMA não ajudou**: 3,1 s por imagem e desempenho menor que o E5 de um estágio. Ela é significativamente inferior à fusão simples. Uma hipótese, coerente com o próprio desenho do MoMA, é que sem o preditor ajustado (LoRA) o resumo textual perde parte da informação numérica das probabilidades.
5. **O fine-tuning do agente visual é decisivo**: E3 − E2 = +0,117. Com o E2, todas as integrações ficam bem abaixo das versões com E3.
6. **Classes difíceis**:
   - **SCC** é a pior classe em todos os métodos (F1 entre 0,21 e 0,42). Ela é confundida principalmente com BCC: no E5, 16 dos 28 SCC foram classificados como BCC.
   - **MEL** tem 7 imagens no teste, então cada acerto muda o F1 em ~0,1. As diferenças nessa classe (por exemplo, E5 0,73 contra E4 0,67) não sustentam conclusões.
7. **Prompt** (validação): incluir a revocação por classe dos agentes ("confiabilidade") derrubou o macro-F1 de 0,689 para 0,441 (E3) e de 0,610 para 0,232 (E2). O modelo se ancora no maior número apresentado (NEV 0,94) e prevê NEV em excesso. Pedir raciocínio antes da resposta (P2) também piorou.
8. **Robustez da saída**: foram 5.264 consultas à LLM no total: 4.606 de classificação e 658 de resumo do agregador estilo MoMA, somando validação e teste e excluindo os testes de funcionamento. Houve **0 respostas inválidas ou falhas** registradas nos arquivos finais, graças à gramática JSON. As 30 falhas de infraestrutura do desligamento foram reprocessadas e ficam registradas à parte.
9. **Diferença entre validação e teste**: todos os métodos escolhidos na validação caem no teste:
   - E4: 0,770 → 0,707;
   - E5: 0,689 → 0,671;
   - E5-MoMA: 0,693 → 0,627;
   - E6: 0,746 → 0,689.

   Isso confirma o otimismo esperado das métricas de validação, que foram usadas para seleção.

## 4. Análise por lesão (279 lesões; média das probabilidades, ou voto majoritário no E5)

| Exp. | Acur. balanc. | Macro-F1 | AUROC |
|---|---:|---:|---:|
| E1 | 0,595 | 0,572 | 0,899 |
| E2 | 0,537 | 0,537 | 0,881 |
| E3 | 0,646 | 0,644 | 0,907 |
| E4 ponderada (E1+E3) | 0,720 | 0,711 | 0,946 |
| E5 (E1+E3) | 0,660 | 0,676 | não se aplica |
| E5-MoMA M2 (E1+E3) | 0,660 | 0,632 | não se aplica |
| E6 | 0,720 | 0,681 | 0,936 |

A ordenação é a mesma da análise por imagem.

## 5. Variabilidade entre sementes (E3 e E6; sementes 42, 7, 123)

| Exp. | Macro-F1 val (média ± dp) | Macro-F1 teste (média ± dp) | AUROC teste |
|---|---:|---:|---:|
| E3 | 0,643 ± 0,015 | 0,643 ± 0,000 | 0,906 ± 0,009 |
| E6 | 0,734 ± 0,023 | 0,685 ± 0,021 | 0,925 ± 0,007 |

O macro-F1 de teste do E3 coincidiu nas três sementes (0,642–0,643), mas as matrizes e a AUROC diferem. O desvio-padrão do E6 (~0,02) é da mesma ordem de várias diferenças entre métodos, o que reforça a cautela ao interpretar diferenças pequenas.

## 6. Custo computacional (RTX 3060 Ti 8 GB, execução local)

| Exp. | Modelos | GPU | Inferência por imagem (pipeline) | Treino | Pico de GPU |
|---|---:|---|---:|---:|---:|
| E1 | 1 | não | 0,27 ms | 1,1 s | – |
| E2 | 2 | sim (extração) | 1,0 ms | 4,6 s | 373 MiB |
| E3 | 1 | sim | 0,70 ms (lote 64); 15 ms (lote 1) | 291 s | 1.459 MiB |
| E4 (E1+E3) | 2 | sim | 0,97 ms | 292 s | 1.459 MiB |
| E5 (E1+E3) | 3 | sim | ~990 ms | 292 s (só especialistas) | 1.459 MiB + ~5,2 GB (LLM) |
| E5-MoMA (E1+E3) | 3 (LLM chamada 2×) | sim | ~3.150 ms | 292 s | idem |
| E6 | 1 | sim | 0,70 ms | 227 s | 1.459 MiB |

Notas:
- Nenhum experimento usa serviços externos; tudo roda localmente.
- A LLM não tem treino (zero-shot). O carregamento do modelo leva ~10 s.
- A latência da LLM exclui as pausas da proteção térmica.

## 7. Figuras e tabelas para o texto

- `resultados/figuras/teste_macro_f1_experimentos.png`: macro-F1 com IC 95% de todos os experimentos.
- `resultados/figuras/teste_f1_por_classe.png`: mapa de calor do F1 por classe.
- `resultados/figuras/teste_desempenho_vs_custo.png`: macro-F1 × tempo de inferência (escala log).
- `resultados/figuras/confusao_teste_<exp>.png`: matrizes de confusão (contagens e % por linha).
- `resultados/figuras/e3_curvas_treinamento.png`: perda e macro-F1 de validação do E3.
- `resultados/tabelas/resultados_teste.md`: todas as tabelas, incluindo precisão e revocação por classe.
- `resultados/tabelas/teste_por_imagem.csv`, `teste_por_lesao.csv`, `teste_comparacoes_pareadas.csv` e `sementes_e3_e6*.csv`.
- Das análises posteriores:
  - `resultados/figuras/e7_backbones_macro_f1.png` (seção 9);
  - `resultados/figuras/b_grade_llm_teste.png` (seção 10);
  - `resultados/figuras/d_cv_macro_f1.png` (seção 14);
  - `resultados/figuras/sintese_llm_vs_e4.png` (seção 15).

## 8. Análise A: concordância entre agentes e comportamento da LLM

Script `scripts/analise_a_concordancia.py`; saídas em `resultados/analises/A_*` e na figura `resultados/figuras/A_acerto_por_concordancia_teste.png`. É uma análise descritiva, sem nenhuma escolha de modelo.

**Teste (329 imagens).** Os agentes E1 e E3 **concordam em 55%** das imagens. Nesses casos, a LLM praticamente repete a resposta comum (99%) e não corrige nenhum dos 22 erros compartilhados (acerta 1). Nos **147 casos de discordância** (45%):

| Situação | n | Acerto da fusão E4 | Acerto da LLM E5 | Acerto do E5-MoMA |
|---|---:|---:|---:|---:|
| Só o agente clínico acertou | 49 | **0,78** | 0,39 | 0,55 |
| Só o agente visual acertou | 73 | 0,78 | **0,93** | 0,71 |
| Ambos erraram | 25 | 0,16 | 0,08 | 0,04 |

- **A LLM tem viés a favor do agente visual.** Nas discordâncias, a resposta do E5 coincide com o agente visual em **78%** dos casos e com o clínico em só 19%. A fusão ponderada fica equilibrada (53% contra 44%). O E5-MoMA é intermediário (63% contra 35%). O mesmo padrão aparece na validação (79% contra 18%).
- Esse viés explica por que a LLM não supera a fusão: ela ganha quando a imagem está certa, mas perde mais quando só a ficha clínica está certa. O teste de McNemar dá E5 certo e fusão errada em 16 imagens, e o inverso em 27 (p = 0,126 no teste; p = 0,003 na validação).
- **Na prática, a LLM se comporta como uma média enviesada para a imagem.** A resposta do E5 coincide com o argmax da média simples das probabilidades em 90% das imagens.
- **SCC**: das 28 imagens de SCC, o E5 classifica 16 como BCC. O agente visual sozinho classifica 14 assim e a fusão, 9. O viés visual agrava a principal confusão do problema.
- **A confiança declarada tem algum valor informativo**: AUROC acerto × confiança de 0,68 no E5 e 0,76 no E5-MoMA. Os acertos têm confiança média maior (0,83 contra 0,75 no E5). Ela não é uma probabilidade calibrada, mas poderia servir para sinalizar casos duvidosos.
- Contra o agente visual isolado, o E5 tem 22 acertos a mais e 7 a menos (McNemar p = 0,008). Contra o clínico, 71 a mais e 32 a menos (p < 0,001). Ou seja, a LLM integra de fato informação das duas fontes, ainda que com um peso desequilibrado.

## 9. E7: comparação de backbones visuais (congelado × fine-tuning)

Os scripts são `scripts/e7_backbones_visuais.py` e `scripts/e7_resumo.py`; a tabela completa está em `resultados/tabelas/e7_backbones.md` e a figura em `resultados/figuras/e7_backbones_macro_f1.png`. Os protocolos são idênticos aos do E2 e do E3. Os transformers usam lr de backbone de 2e-5, fixado a priori. No fine-tuning, os valores são média ± dp das sementes 42, 7 e 123.

| Backbone | Param. | Congelado: val / teste | Fine-tuning: val / teste |
|---|---:|---:|---:|
| EfficientNet-B0 | 4,0 M | 0,540 / 0,525 | 0,643 ± 0,015 / 0,643 ± 0,000 |
| ResNet-50 | 23,5 M | 0,490 / 0,503 | 0,644 ± 0,007 / 0,645 ± 0,013 |
| ConvNeXt-Tiny | 27,8 M | 0,561 / 0,589 | **0,678 ± 0,004** / 0,666 ± 0,001 |
| ViT-B/16 | 85,8 M | 0,544 / 0,584 | 0,644 ± 0,017 / 0,676 ± 0,027 |
| DINOv2 ViT-S/14 | 21,6 M | 0,582 / 0,576 | 0,631 ± 0,021 / 0,662 ± 0,047 |

- **O fine-tuning supera o congelado em todos os 5 backbones**, com +0,06 a +0,15 de macro-F1 no teste. A conclusão do E2 × E3 se generaliza.
- O **ConvNeXt-Tiny** é o melhor na validação e o mais estável entre sementes. O ViT-B tem a maior média no teste, mas não foi o escolhido pela validação. A **EfficientNet-B0**, com 7 vezes menos parâmetros e a menor latência (0,7 ms), fica estatisticamente próxima dos demais.
- Entre os congelados, o **DINOv2** (auto-supervisionado) é o melhor na validação.
- **Robustez do protocolo.** A grade de C foi estendida para 3e-5 e 1e-4 porque o ResNet-50 congelado tinha escolhido o limite inferior; nenhum congelado mudou. O ConvNeXt-Tiny com semente 42 foi repetido porque outra sessão rodou um treino concorrente por ~1 min, o que contaminou o tempo; o resultado foi idêntico (0,677). Os arquivos substituídos estão em `resultados/arquivo_substituidos_e7/`.
- A partir do ConvNeXt com semente 42, o script do E7 foi substituído por uma versão equivalente escrita pela outra sessão. A receita de treino é a mesma; mudam apenas os nomes de campos do JSON e o lote de inferência (64 em vez de 32), sem efeito nas predições.

**E4 com cada agente visual (validação).** As melhores fusões foram E1 + ConvNeXt (produto) com 0,774, E1 + EfficientNet (ponderada) com 0,770 e E1 + ResNet-50 (produto) com 0,748. A fusão melhora todos os agentes visuais.

## 10. Etapa B: 4 LLMs × 5 agentes visuais (prompt P1_direto fixo)

O script é `scripts/analise_b_grade_llm.py`; a tabela completa está em `resultados/tabelas/b_grade_llm.md` e a figura em `resultados/figuras/b_grade_llm_teste.png`. O fatorial completo foi relatado inteiro, e nenhuma combinação foi escolhida pelo teste. Cada LLM foi comparada, em cada agente visual, com a fusão E4 cuja regra foi escolhida na validação para aquele agente. Foram 43 execuções no total, com 0 respostas inválidas.

**Médias por LLM nos 5 agentes visuais (teste):**

| LLM | Macro-F1 val | Macro-F1 teste | LLM − visual isolado | LLM − fusão E4 | Discordâncias: segue a imagem | Latência |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 2 9B** | 0,722 | **0,725** | **+0,073** | **+0,000** | 0,66 | 1,09 s |
| Qwen2.5 7B | 0,697 | 0,674 | +0,022 | −0,051 | 0,74 | 0,74 s |
| Llama 3.1 8B | 0,686 | 0,666 | +0,013 | −0,059 | 0,82 | 0,96 s |
| Llama 3.2 3B | 0,454 | 0,421 | −0,231 | −0,304 | 0,68 | 0,45 s |

Principais achados:
1. **A escolha da LLM importa tanto quanto a do agente visual.** O Gemma 2 9B foi a melhor LLM com todos os agentes visuais. Ele melhora significativamente o agente visual isolado em 4 de 5 casos: EfficientNet +0,071, ResNet-50 +0,079, ViT-B +0,062 e DINOv2 +0,122, todos com IC que exclui zero.
2. **O Gemma 2 9B empata, em média, com a fusão simples** (diferença média de 0,000). Com o ResNet-50, ele a supera com significância: +0,060, IC [0,003; 0,125]. É o único caso em que a integração por LLM vence a fusão simples, e ele **não se replica** com XGBoost ou CatBoost como agente clínico (seção 15). O Llama 3.1 8B e o Qwen2.5 7B ficam abaixo da fusão na maioria das combinações; com ConvNeXt, ViT-B e DINOv2, a diferença é significativa.
3. **O modelo de 3B não serve como integrador**: macro-F1 de 0,41–0,43, abaixo até dos agentes isolados. Na validação com E3, em 63 casos em que os dois agentes indicavam ACK, ele respondeu SEK em 43. As justificativas afirmam que os agentes "atribuem alta probabilidade a SEK", o que é falso: o modelo **lê errado a própria entrada**. Isso mostra um limite inferior de tamanho para a LLM integradora.
4. **Viés pela imagem.** Nas discordâncias, todas as LLMs seguem mais o agente visual que o clínico, e a fusão simples é mais equilibrada. No nível das LLMs, a que menos segue a imagem (Gemma, 66%) foi a melhor. Entre as 15 combinações das LLMs de 7–9B, porém, a correlação entre esse viés e o ganho sobre a fusão não é significativa (Spearman −0,18; p = 0,53). Esse achado deve ser tratado como descritivo.
5. **Escolha pela validação.** A melhor combinação com LLM na validação foi Gemma + ConvNeXt (0,756 val, **0,696 teste**). A melhor fusão na validação foi E4 produto com ConvNeXt (0,774 val, **0,747 teste**). Pela regra de escolher na validação, a fusão simples continua à frente no teste. As combinações Gemma + DINOv2 (0,749) e Gemma + ViT-B (0,746) tiveram valores maiores no teste, mas não foram as escolhidas pela validação e são relatadas apenas como parte da grade.
6. **Robustez do prompt (validação, E3).** O P2_raciocínio foi pior que o P1 para Llama 8B, Qwen e Gemma (−0,05 a −0,07). Só no Llama 3B ele foi marginalmente melhor (0,468 contra 0,459), e por isso também foi ao teste, onde marcou 0,440 contra 0,411 do P1. O modelo de 3B continua inadequado com os dois prompts. A escolha do P1, feita com o Llama 8B, não favoreceu apenas o Llama.
7. **Limitação do prompt.** O texto fixo descreve o agente de imagem como "convolutional neural network" também para o ViT-B e o DINOv2, que são transformers. O prompt foi mantido idêntico para preservar a comparabilidade; o nome correto do modelo aparece no texto de cada caso.

## 11. Etapa C: prompt few-shot (6 exemplos fixos do treino)

Os scripts são `scripts/c_fewshot_preparar.py`, `scripts/rodar_c_fewshot.sh` e `scripts/analise_c_fewshot.py`. A tabela está em `resultados/tabelas/c_fewshot.md`, e os exemplos e a decisão estão em `resultados/fewshot/`.

**Desenho, fixado a priori:**
- k = 6 exemplos fixos, uma imagem de uma lesão de cada classe, sorteados do **treino** (semente 42). Não houve escolha manual.
- As probabilidades mostradas nos exemplos vêm de **agentes treinados sem os 6 pacientes dos exemplos**: Random Forest base e agente visual com a mesma receita do fine-tuning, semente 4242. Assim refletem o comportamento real dos agentes fora da amostra.
- Os exemplos entram como turnos de conversa (caso → JSON com o diagnóstico confirmado).
- Escopo: 3 LLMs (Gemma 2 9B, Qwen2.5 7B, Llama 3.1 8B) × 2 agentes visuais (E3, ConvNeXt), com prompt P1. O few-shot vai ao teste só onde supera o zero-shot na validação.
- O prompt tem ~1.700 tokens e cabe no contexto de todas as LLMs.

Por acaso, o sorteio produziu exemplos em que só o agente clínico acerta (MEL e SCC na versão E3), o que em princípio poderia corrigir o viés pela imagem.

**Resultados:**

| LLM | Visual | Zero-shot val | Few-shot val | Few-shot teste | Few − zero (teste) [IC] | Few − E4 (teste) [IC] |
|---|---|---:|---:|---:|---:|---:|
| Gemma 2 9B | EfficientNet-B0 | 0,740 | 0,717 | não vai | – | – |
| Gemma 2 9B | ConvNeXt-Tiny | 0,756 | 0,705 | não vai | – | – |
| Qwen2.5 7B | EfficientNet-B0 | 0,723 | 0,725 | 0,703 | +0,007 [−0,040; 0,053] | −0,005 [−0,074; 0,056] |
| Qwen2.5 7B | ConvNeXt-Tiny | 0,729 | 0,681 | não vai | – | – |
| Llama 3.1 8B | EfficientNet-B0 | 0,689 | 0,718 | 0,658 | −0,012 [−0,105; 0,097] | −0,049 [−0,113; 0,009] |
| Llama 3.1 8B | ConvNeXt-Tiny | 0,712 | 0,695 | não vai | – | – |

- **O few-shot não melhorou a integração.** Na validação, piorou 4 de 6 combinações e melhorou 2. No teste, nenhuma das duas mostrou ganho significativo, e o ganho do Llama na validação (+0,029) não se replicou (−0,012).
- Os exemplos tendem a derrubar o F1 de MEL na validação com ConvNeXt (Gemma: 0,71 → 0,42), o que sugere ancoragem nos poucos casos mostrados. Com 6 exemplos fixos, cada classe é representada por um único caso.
- Isso reforça a conclusão das etapas anteriores: técnicas de prompt (confiabilidade, raciocínio, exemplos) não superaram a fusão simples. A escolha do modelo de linguagem teve efeito maior que a do prompt.
- Problema operacional registrado: a primeira tentativa de levar as duas combinações ao teste falhou antes de rodar, porque o arquivo de decisão estava gravado com CRLF. O script foi corrigido e as duas execuções foram refeitas sem alterar nenhuma decisão.

## 12. E8: referência multimodal "pesada" (modelo de visão e linguagem, zero-shot)

Script `scripts/e8_vlm_multimodal.py`, com predições em `resultados/predicoes/e8_vlm_qwen25vl7b_*`.

**Configuração:**
- O E8 atende ao objetivo do TCC 1 de comparar com "modelos multimodais mais pesados".
- Um único modelo grande e genérico, o **Qwen2.5-VL-7B-Instruct** (GGUF Q4_K_M com projetor de visão f16, ~6 GB de VRAM, via llama.cpp), recebe a **foto** (448×448) e a **mesma ficha clínica textual** do E5.
- Não usa agentes especialistas nem treino no domínio. O prompt é fixo, a temperatura é 0 e a saída é JSON restrito.
- Foi uma configuração única, sem escolhas. Os SHA-256 dos dois arquivos foram verificados.
- O **MedGemma** (Google) foi descartado por **contaminação confirmada**. O relatório técnico (Sellergren et al., arXiv 2507.05201, Seção 2.1.1, Tabela 1) lista a PAD-UFES-20, com 2.047 imagens, entre os dados de **treino**, nas etapas de aprimoramento do codificador de visão e de pré-treino ("Vision, PT"). Os model cards do MedGemma 4B e 1.5 também a citam como fonte de treino. Como a PAD-UFES-20 não tem divisão oficial, as imagens do nosso teste provavelmente foram vistas pelo modelo. O mesmo vale para o **MedSigLIP**, que compartilha os pesos desse codificador.

**Resultados:**

| | Validação | Teste |
|---|---:|---:|
| Macro-F1 | 0,282 | **0,312** [IC 95%: 0,241; 0,374] |
| Acurácia balanceada | 0,411 | 0,453 |
| Respostas inválidas | 0 | 0 |
| Latência | 0,96 s | 0,96 s |

- **É de longe o pior método.** Fica abaixo até do agente clínico isolado (teste 0,565) e muito abaixo da arquitetura leve: fusão simples 0,707–0,747, e LLM integradora com Gemma 0,696–0,749.
- **Falha sistemática em ACK.** Das 104 ACK do teste, 86 foram classificadas como SEK, e o modelo nunca prevê ACK. Também prevê SEK em excesso: 197 de 329 no teste.
- **Interpretação:** um modelo multimodal genérico, sem conhecimento específico do domínio, não substitui especialistas treinados nos dados, mesmo usando mais memória. Isso sustenta a proposta do TCC de usar **especialistas leves e treinados**, deixando à LLM apenas a integração.
- Limitação: só foi avaliado um VLM, em zero-shot e com resolução de 448 px. Um VLM com fine-tuning ou um VLM médico sem contaminação poderia se sair melhor.

## 13. E1c: escolha do modelo do agente clínico (opções do TCC 1)

O TCC 1 lista regressão logística, Random Forest, XGBoost, LightGBM e CatBoost para os dados tabulares. Todos foram comparados com o **mesmo protocolo do E1**, junto com o HistGradientBoosting do scikit-learn:
- mesmas 8 variáveis e uma linha por lesão;
- pesos de classe balanceados;
- grade pequena de hiperparâmetros escolhida pelo macro-F1 na validação;
- teste avaliado uma única vez.

Script `scripts/e1c_comparacao_clinico.py`; tabela em `resultados/tabelas/e1c_agente_clinico.md`.

| Modelo | Macro-F1 val | Macro-F1 teste [IC 95%] | Δ vs RF no teste [IC] | AUROC teste |
|---|---:|---:|---:|---:|
| XGBoost | **0,640** | 0,529 [0,455; 0,603] | −0,036 [−0,105; 0,045] | 0,864 |
| CatBoost | 0,627 | 0,578 [0,481; 0,653] | +0,013 [−0,075; 0,110] | 0,882 |
| **Random Forest (E1)** | 0,624 | 0,565 [0,462; 0,642] | – | **0,889** |
| LightGBM | 0,614 | 0,520 [0,442; 0,604] | −0,044 [−0,126; 0,046] | 0,870 |
| Regressão logística | 0,601 | 0,547 [0,458; 0,624] | −0,017 [−0,071; 0,036] | 0,873 |
| HistGradientBoosting | 0,582 | 0,508 [0,424; 0,596] | −0,057 [−0,141; 0,033] | 0,843 |

- O RF reproduziu exatamente o E1 (0,624 na validação e 0,565 no teste), o que confirma o protocolo.
- **Nenhum modelo é significativamente diferente do RF no teste**: todos os ICs das diferenças incluem zero. Na validação, os três melhores (XGBoost, CatBoost e RF) estão a 0,016 entre si, dentro do ruído de uma validação com 329 imagens e 8 MEL.
- O XGBoost foi o melhor na validação, mas teve um dos piores resultados no teste (0,529), o que indica sobreajuste à validação na busca de hiperparâmetros. O RF, com a grade mais ampla (36 configurações), foi o mais estável entre validação e teste e teve a maior AUROC no teste.
- **Sensibilidade na fusão simples**, trocando o agente clínico:

  | Agente clínico | E4 com ConvNeXt (produto): val / teste | E4 com E3 (média): val / teste |
  |---|---:|---:|
  | RF | 0,774 / 0,747 | 0,763 / 0,724 |
  | XGBoost | 0,785 / 0,726 | 0,753 / 0,685 |
  | CatBoost | 0,793 / 0,742 | 0,765 / 0,686 |

  A conclusão de que a fusão supera os agentes isolados se mantém com qualquer agente clínico.
- **Justificativa para o texto:** o RF foi mantido porque os modelos tabulares avaliados são estatisticamente equivalentes nesta base. O RF teve desempenho entre os melhores na validação, a maior AUROC e a maior estabilidade validação–teste. Além disso, trocá-lo exigiria refazer as etapas de LLM sem perspectiva de ganho. Isso substitui uma escolha arbitrária por uma escolha comparada.

## 14. Etapa D: validação cruzada por paciente (análise complementar de robustez)

Os scripts são `scripts/d_cv_agentes.py`, `scripts/d_cv_llm.py` e `scripts/d_cv_analise.py`, com a fila em `scripts/rodar_d_cv.sh`. A tabela está em `resultados/tabelas/d_cv.md`, e as partições em `resultados/cv/folds.csv`. A divisão original **não foi alterada** e continua sendo a avaliação principal.

**Desenho, fixado a priori:**
- 5 partições por paciente (StratifiedGroupKFold, semente 42) sobre as 2.298 imagens, com ~460 imagens e 10–11 MEL por partição.
- Em cada partição, ~15% dos pacientes de treino formam a validação interna, usada só para early stopping e para o peso da fusão ponderada.
- As configurações são as já escolhidas (RF do E1, receita de fine-tuning, prompt P1_direto), sem nova busca.
- Cada imagem é predita uma vez, fora da amostra. As comparações usam **2.298 imagens**, com ICs de ~±0,03 contra ~±0,08 no teste original.
- Métodos: agente clínico; EfficientNet-B0 e ConvNeXt-Tiny com fine-tuning; fusões E4; Gemma 2 9B + ConvNeXt (melhor combinação com LLM na validação); Llama 3.1 8B + EfficientNet (pipeline original do E5).
- O E6 ficou de fora por custo.
- Houve 0 respostas inválidas em 4.596 consultas.
- Um reinício do Windows Update (22/11, 04:29) interrompeu a partição 1. Ela foi refeita do início e o resultado da EfficientNet foi idêntico (0,569, época 7).

| Método | Macro-F1 agregado [IC 95%] | Por partição (média ± dp) | F1 SCC | F1 MEL |
|---|---:|---:|---:|---:|
| E4 produto + ConvNeXt | **0,704** [0,673; 0,731] | 0,706 ± 0,012 | 0,42 | 0,58 |
| E4 média + ConvNeXt | 0,700 [0,670; 0,726] | 0,698 ± 0,019 | 0,40 | 0,64 |
| E5 Gemma 2 9B + ConvNeXt | 0,693 [0,662; 0,719] | 0,690 ± 0,033 | 0,40 | 0,62 |
| E4 produto + EfficientNet | 0,692 [0,662; 0,720] | 0,690 ± 0,017 | 0,33 | 0,64 |
| E4 média + EfficientNet | 0,674 [0,643; 0,702] | 0,673 ± 0,015 | 0,33 | 0,60 |
| E4 ponderada + ConvNeXt | 0,669 [0,637; 0,697] | 0,666 ± 0,042 | 0,39 | 0,56 |
| E4 ponderada + EfficientNet | 0,666 [0,635; 0,694] | 0,664 ± 0,030 | 0,30 | 0,63 |
| E5 Llama 3.1 8B + EfficientNet | 0,637 [0,605; 0,667] | 0,638 ± 0,025 | 0,27 | 0,53 |
| Visual ConvNeXt-Tiny (FT) | 0,633 [0,602; 0,661] | 0,633 ± 0,044 | 0,34 | 0,49 |
| Visual EfficientNet-B0 (FT) | 0,594 [0,561; 0,624] | 0,591 ± 0,028 | 0,27 | 0,48 |
| E1 Clínico (RF) | 0,573 [0,541; 0,602] | 0,571 ± 0,015 | 0,27 | 0,43 |

| Diferença pareada (agregado) | Δ macro-F1 | IC 95% |
|---|---:|---:|
| E4 produto + ConvNeXt − ConvNeXt | +0,071 | [0,047; 0,093] |
| E4 produto + ConvNeXt − clínico | +0,131 | [0,101; 0,162] |
| E4 ponderada + EfficientNet − EfficientNet | +0,072 | [0,049; 0,097] |
| **Gemma + ConvNeXt − ConvNeXt** | **+0,059** | [0,040; 0,080] |
| **Gemma + ConvNeXt − E4 produto + ConvNeXt** | **−0,011** | [−0,029; 0,006] |
| Llama 8B + EfficientNet − EfficientNet | +0,043 | [0,028; 0,058] |
| Llama 8B + EfficientNet − E4 ponderada + EfficientNet | −0,029 | [−0,051; −0,008] |
| ConvNeXt − EfficientNet | +0,039 | [0,006; 0,072] |

**Conclusões robustas**, agora com ICs estreitos:
1. **A integração multimodal supera os agentes isolados com significância**, de +0,06 a +0,13 de macro-F1, por qualquer método de integração.
2. **A melhor LLM (Gemma 2 9B) é estatisticamente equivalente à fusão simples.** A diferença é de −0,011, e o IC exclui diferenças maiores que 0,03 em qualquer direção. A LLM do pipeline original (Llama 3.1 8B) é significativamente **inferior** à fusão (−0,029).
3. **As regras fixas (produto e média) superam a fusão ponderada**, cujo peso é ajustado na validação interna (0,704 contra 0,669 com ConvNeXt). Ajustar o peso em uma validação pequena sobreajusta, e as regras sem parâmetros são mais robustas. Na divisão original, a ponderada foi escolhida para a EfficientNet; a validação cruzada mostra que essa escolha não generaliza.
4. **O ConvNeXt-Tiny supera a EfficientNet-B0 de forma significativa** (+0,039). No teste original eles pareciam empatados.
5. Os valores absolutos da validação cruzada são um pouco menores que os do teste original (por exemplo, E4 produto + ConvNeXt: 0,704 contra 0,747). Isso é esperado: os modelos treinam com ~1.575 imagens em vez de 1.640, e o teste original tem variância alta. A ordenação dos métodos se mantém.

## 15. Sensibilidade ao agente clínico (RF × XGBoost × CatBoost)

Os scripts são `scripts/rodar_sens_clinico.sh` (fila) e `scripts/analise_sens_clinico.py` (análise). A tabela está em `resultados/tabelas/sens_clinico.{csv,md}`.

**Pergunta:** as conclusões da etapa B dependem de o agente clínico ser o Random Forest? Elas eram: o Gemma empata com a fusão simples, e as demais LLMs ficam abaixo dela.

**Desenho, fixado a priori (decisão do usuário: grade completa):**
- O fatorial da etapa B foi repetido com os dois agentes clínicos alternativos que mais se aproximaram do RF no E1c, o **XGBoost** e o **CatBoost**.
- São 4 LLMs × 5 agentes visuais (fine-tuning, semente 42) × 2 agentes clínicos, cada um na validação e no teste: **80 execuções**, todas com o prompt P1_direto fixo.
- Para cada agente clínico, a fusão E4 foi **recalculada com o mesmo agente clínico**, com a regra (média, ponderada com w ∈ {0; 0,05; …; 1} ou produto) escolhida pelo macro-F1 de validação.
- A diferença LLM − E4 no teste foi avaliada com bootstrap pareado por paciente (2.000 réplicas).
- O texto do caso continua dizendo "Random Forest", porque o prompt foi mantido idêntico. Só mudam as probabilidades do agente clínico.
- Houve **0 respostas inválidas e 0 falhas de infraestrutura** nas 80 execuções.

**Médias sobre os 5 agentes visuais (teste, macro-F1 por imagem):**

| LLM | LLM com RF | LLM com XGBoost | LLM com CatBoost | LLM − E4, RF | LLM − E4, XGBoost | LLM − E4, CatBoost |
|---|---:|---:|---:|---:|---:|---:|
| **Gemma 2 9B** | **0,725** | **0,699** | **0,707** | **+0,000** | **+0,008** | **−0,015** |
| Qwen2.5 7B | 0,674 | 0,693 | 0,703 | −0,051 | +0,002 | −0,019 |
| Llama 3.1 8B | 0,666 | 0,665 | 0,666 | −0,059 | −0,026 | −0,057 |
| Llama 3.2 3B | 0,421 | 0,411 | 0,416 | −0,304 | −0,280 | −0,306 |
| *E4 (referência)* | *0,725* | *0,691* | *0,722* | | | |

**Combinações (de 5 agentes visuais) em que a LLM difere significativamente da E4 no teste** (melhor / pior):

| LLM | RF | XGBoost | CatBoost |
|---|:---:|:---:|:---:|
| Gemma 2 9B | 1 / 0 | 0 / 0 | 0 / 0 |
| Qwen2.5 7B | 0 / 2 | 0 / 0 | 0 / 0 |
| Llama 3.1 8B | 0 / 3 | 0 / 0 | 0 / 4 |
| Llama 3.2 3B | 0 / 5 | 0 / 5 | 0 / 5 |

**Achados:**
1. **A conclusão central se mantém: nenhuma LLM supera a fusão simples de forma consistente.** Com o Gemma 2 9B, a diferença média para a E4 fica entre −0,015 e +0,008 com os três agentes clínicos, e nenhuma das 10 combinações com XGBoost ou CatBoost é significativa.
2. **A vitória do Gemma + ResNet-50 sobre a E4 (+0,060, seção 10) não se replica.** Com XGBoost, a diferença é +0,044 [−0,035; 0,132]; com CatBoost, +0,010 [−0,043; 0,065]. Esse resultado deve ser apresentado como específico de uma combinação, não como evidência de superioridade da LLM. Isso é coerente com a etapa D, que mostrou equivalência.
3. **O Gemma continua sendo a melhor LLM:** fica no topo em 13 das 15 combinações agente clínico × agente visual na validação e em 11 de 15 no teste. Com XGBoost e CatBoost, porém, o **Qwen2.5 7B se aproxima do Gemma** (0,693 contra 0,699; 0,703 contra 0,707), e a desvantagem do Qwen observada com o RF (−0,051) cai para −0,019 a +0,002, sem significância. Então a distância entre Gemma e Qwen relatada na etapa B depende em parte do agente clínico.
4. **O Llama 3.1 8B fica abaixo da E4 com todos os agentes clínicos** (média de −0,026 a −0,059). A significância varia: 3 de 5 combinações com RF, 4 de 5 com CatBoost e nenhuma com XGBoost. Com o XGBoost, a E4 também é mais fraca no teste (0,691), por causa do sobreajuste à validação já visto no E1c.
5. **O Llama 3.2 3B é inadequado em todas as 15 combinações** (0,41–0,42, significativamente pior que a E4 em todas).
6. **O desempenho do Llama 3.1 8B quase não muda com o agente clínico.** A amplitude média entre os três agentes clínicos, para o mesmo agente visual, é de 0,017 no teste (Gemma 0,033, Qwen 0,038, E4 0,038). Isso é coerente com a análise A: o Llama segue o agente visual em ~80% das discordâncias e, por isso, aproveita pouco a informação clínica.
7. **Escolha pela validação:** nas 15 combinações agente clínico × agente visual, a E4 tem macro-F1 de validação maior que a melhor LLM. Quem escolhesse o método pela validação escolheria sempre a fusão simples.

A figura `resultados/figuras/sintese_llm_vs_e4.png`, gerada por `scripts/sintese_final.py`, mostra as 60 diferenças com seus ICs, e `resultados/tabelas/sintese_llm_vs_e4.md` traz a mesma informação em tabela. A síntese geral para a escrita está em [sintese_para_escrita.md](sintese_para_escrita.md).

**Conclusão para o texto:** as conclusões qualitativas da etapa B não dependem do agente clínico. A integração por LLM de 7–9B alcança, no melhor caso, a fusão simples, sem superá-la de forma reprodutível. O modelo de 3B falha sempre. A escolha da LLM pesa mais que a do agente clínico. As diferenças finas (Gemma contra Qwen, ou a vitória isolada do Gemma + ResNet) não são robustas.

## 16. Limitações para a discussão

- **Tamanho do teste.** O teste original é pequeno (329 imagens, ICs de ~±0,08). Isso foi mitigado pela validação cruzada por paciente (seção 14, 2.298 imagens, ICs de ~±0,03) e pela repetição da grade com três agentes clínicos (seção 15), mas ela cobriu só os métodos principais (sem E6, E5-MoMA, few-shot e E8) e duas das 20 combinações LLM × agente visual.
- **Classes raras.** MEL tem 7 imagens no teste original e ~52 no total; SCC tem 28 no teste. O F1 dessas classes tem variância alta.
- **AUROC.** As LLMs não produzem probabilidades, então não há AUROC para o E5 e o E8. A "confiança" declarada não foi usada como probabilidade.
- **Desvios em relação ao MoMA.** O E5-MoMA foi avaliado só com o agente visual E3, e o preditor é zero-shot, enquanto o do MoMA original é treinado com LoRA. Não houve fine-tuning de nenhuma LLM, por escopo.
- **LLMs testadas.** Foram 4 LLMs de 3 a 9 bilhões de parâmetros, todas quantizadas (Q4_K_M), e 1 VLM genérico. Não foram testados modelos maiores (por exemplo, 70B) nem VLMs médicos, porque o MedGemma está contaminado com a PAD-UFES-20.
- **Prompt.** O prompt é fixo e foi escolhido na validação com o Llama 3.1 8B; a checagem do P2 indica que essa escolha não favoreceu só o Llama. O texto descreve o agente de imagem como CNN e o clínico como Random Forest mesmo nas variantes com transformers e com XGBoost/CatBoost, para manter a comparabilidade.
- **Correlação entre imagens.** A divisão foi feita por paciente, mas as imagens de uma mesma lesão são correlacionadas; por isso também foi feita a análise por lesão.
- **Uso da validação.** A validação foi usada para várias escolhas (early stopping, regras e pesos de fusão, prompt, few-shot). As métricas de validação são otimistas; o teste e a validação cruzada são as estimativas válidas.
- **Interrupções.** A execução teve um desligamento por superaquecimento e um reinício pelo Windows Update. Todas as etapas afetadas foram retomadas, com reprocessamento registrado das falhas de infraestrutura e resultados reproduzidos de forma idêntica onde verificado.
