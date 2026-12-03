# Síntese dos resultados para a escrita do TCC

Este é um mapa das conclusões, com os números que as sustentam e onde cada um está. O detalhe completo fica em [resultados_experimentos.md](resultados_experimentos.md) (seção indicada como "R§") e em [metodologia_experimentos.md](metodologia_experimentos.md) ("M§"). Todos os valores são de macro-F1 por imagem, salvo indicação contrária.

As fontes de evidência são três:
- a **divisão original**: teste com 329 imagens e 197 pacientes, sem uso em nenhuma escolha; IC por bootstrap por paciente;
- a **validação cruzada por paciente**: 2.298 imagens, IC de ~±0,03;
- a **grade de sensibilidade**: 60 combinações LLM × agente visual × agente clínico.

## 1. Perguntas e respostas

**Q1. Combinar imagem e dados clínicos melhora o diagnóstico?** Sim, por qualquer método de integração, e com significância.
- Divisão original:
  - E4 (fusão ponderada E1+E3) 0,707 contra E3 0,642 (+0,065 [0,001; 0,139]) e contra E1 0,565 (+0,143 [0,077; 0,214]) (R§2).
- Validação cruzada:
  - E4 produto + ConvNeXt 0,704 contra ConvNeXt 0,633 (+0,071 [0,047; 0,093]) e contra o agente clínico 0,573 (+0,131) (R§14);
  - Gemma + ConvNeXt contra ConvNeXt: +0,059 [0,040; 0,080].

**Q2. A LLM integradora (arquitetura proposta) é viável?** Sim, como integradora.
- Ela produz respostas sempre válidas: 0 inválidas em 52.630 consultas de classificação (E5, E8, validação cruzada e sensibilidade, somando validação e teste), graças ao JSON restrito por gramática.
- Supera os agentes isolados. O Gemma 2 9B melhora o agente visual com significância em 4 de 5 backbones (R§10).
- Ela roda localmente numa GPU de 8 GB, com a LLM fora da GPU durante o treino dos agentes.

**Q3. A LLM supera a fusão simples?** **Não de forma reprodutível. A melhor LLM, no máximo, empata.**
- Validação cruzada: Gemma + ConvNeXt − E4 produto + ConvNeXt = −0,011 [−0,029; 0,006], ou seja, equivalente. Llama 3.1 8B + EfficientNet − E4 = −0,029 [−0,051; −0,008], significativamente pior (R§14).
- Sensibilidade, com 15 combinações por LLM (R§15; figura `resultados/figuras/sintese_llm_vs_e4.png`):

  | LLM | LLM − E4 (média) | Faixa | Sig. melhor | Sig. pior |
  |---|---:|---:|---:|---:|
  | Gemma 2 9B | −0,002 | −0,051 a +0,060 | 1 | 0 |
  | Qwen2.5 7B | −0,023 | −0,115 a +0,070 | 0 | 2 |
  | Llama 3.1 8B | −0,047 | −0,107 a +0,016 | 0 | 7 |
  | Llama 3.2 3B | −0,297 | −0,349 a −0,251 | 0 | 15 |

- A única vitória significativa (Gemma + ResNet-50 com RF, +0,060) não se replica com XGBoost nem com CatBoost.
- Na validação, a E4 fica acima da melhor LLM em todas as 15 combinações agente clínico × agente visual. Quem escolhesse pela validação ficaria sempre com a fusão.

**Q4. O que mais pesa no desempenho da LLM integradora?**
1. **A escolha da LLM**: há 0,30 de distância entre o 9B e o 3B. O 3B lê errado a própria entrada (R§10).
2. **O agente visual com fine-tuning**: E3 − E2 = +0,117 (R§2). No E7, o fine-tuning vence o congelado em todos os 5 backbones (R§9).
3. **O agente clínico** pesa pouco: ele muda a LLM em até ~0,03, e o Llama 8B quase não reage a ele (R§15).
4. **Técnicas de prompt não ajudaram**:
   - confiabilidade: ancoragem em NEV, de 0,689 para 0,441 (M§6.2);
   - raciocínio (P2): pior em 3 de 4 LLMs (R§10);
   - few-shot: sem ganho no teste (R§11);
   - agregador em dois estágios do MoMA: −0,043 contra o E5 de um estágio, e inferior à E4 (R§2).

**Q5. Por que a LLM não supera a fusão?** É uma interpretação apoiada nos dados, não uma prova causal.
- Nas discordâncias entre os agentes, a LLM segue o agente visual em 66–82% dos casos, enquanto a fusão é equilibrada, com ~53% (R§8, R§10).
- A LLM recebe probabilidades em texto e as usa de forma menos calibrada que uma regra aritmética.
- A correlação entre esse viés e o ganho, nas 15 combinações de 7–9B, não é significativa, então isso deve ser descrito como observação.

**Q6. Um modelo multimodal genérico "pesado" resolve sozinho?** Não.
- Qwen2.5-VL-7B zero-shot: 0,312 [0,241; 0,374], abaixo até do agente clínico, e nunca prevê ACK (R§12).
- O MedGemma ficou de fora por contaminação documentada com a PAD-UFES-20.

**Q7. Qual é o custo da LLM?**
- 0,45–1,1 s por imagem contra ~1 ms da E4 (R§6, R§10).
- VRAM ocupada pela LLM: Llama 3.2 3B 2,6 GB, Qwen2.5 7B 4,7 GB, Llama 3.1 8B 5,2 GB e Gemma 2 9B 6,4 GB.
- O ganho é a justificativa textual, que não foi avaliada clinicamente.

## 2. Mensagem central sugerida

Ganho da integração sobre os agentes isolados na validação cruzada: +0,04 (Llama 8B + EfficientNet) a +0,13 (fusão contra o agente clínico).

Uma arquitetura leve, com especialistas treinados (Random Forest clínico e CNN com fine-tuning) e integração por LLM local de 7–9B sem fine-tuning, é **viável e supera os agentes isolados**. Ela **iguala, mas não supera**, uma fusão tardia simples das probabilidades, que custa ~1.000 vezes menos. A escolha da LLM é o fator crítico, e modelos de 3B não servem. O valor da LLM está na explicação textual, não no acerto.

## 3. Figuras e tabelas recomendadas para o texto

| Uso | Arquivo |
|---|---|
| Resultado principal (divisão original) | `resultados/figuras/teste_macro_f1_experimentos.png`, `resultados/tabelas/resultados_teste.md` |
| Robustez (validação cruzada) | `resultados/figuras/d_cv_macro_f1.png`, `resultados/tabelas/d_cv.md` |
| LLM × fusão em todas as combinações | `resultados/figuras/sintese_llm_vs_e4.png`, `resultados/tabelas/sintese_llm_vs_e4.md`, `resultados/tabelas/sens_clinico.md` |
| Grade de LLMs × agentes visuais | `resultados/figuras/b_grade_llm_teste.png`, `resultados/tabelas/b_grade_llm.md` |
| Backbones visuais (E7) | `resultados/figuras/e7_backbones_macro_f1.png`, `resultados/tabelas/e7_backbones.md` |
| Comportamento da LLM (concordância) | `resultados/figuras/A_acerto_por_concordancia_teste.png` |
| Por classe e confusões | `resultados/figuras/teste_f1_por_classe.png`, `resultados/figuras/confusao_teste_*.png` |
| Custo × desempenho | `resultados/figuras/teste_desempenho_vs_custo.png` |
| Escolha do agente clínico | `resultados/tabelas/e1c_agente_clinico.md` |

## 4. Cuidados de redação

- Reportar o que foi **escolhido na validação** como resultado principal. Os melhores valores de teste da grade (por exemplo, Gemma + DINOv2 0,749) não foram escolhidos e não devem ser apresentados como "o resultado".
- MEL tem 7 imagens no teste: não tirar conclusões por classe para MEL.
- Os ICs da divisão original são largos (~±0,08). As afirmações de equivalência vêm da validação cruzada.
- Desvios do TCC 1 que devem ser declarados:
  - llama.cpp no lugar do Ollama;
  - agregador MoMA com preditor zero-shot, sem LoRA;
  - modelo dermatológico pré-treinado não usado, por risco de contaminação;
  - chave de lesão `patient_id + lesion_id` (1.891 lesões);
  - E1b (variáveis estendidas) excluído por vazamento de `biopsed`.
- Interrupções (superaquecimento e Windows Update): todas foram retomadas e reproduzidas; ver R§16.
