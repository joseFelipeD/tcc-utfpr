#!/usr/bin/env bash
# Etapa B: 4 LLMs x 5 agentes visuais com fine-tuning (semente 42), prompt fixo P1_direto
# (escolhido na validacao com Llama 3.1 8B + E3). Fatorial completo, relatado inteiro:
# nenhuma combinacao e escolhida pelo teste. Retomavel (o e5 pula casos ja respondidos).
# Ao final: checagem de robustez do prompt (P2_raciocinio, so validacao, agente E3) para as
# LLMs novas; P2 so vai ao teste se superar o P1 na validacao (decisao registrada no log).
# Uso (Git Bash, raiz do TCC): bash scripts/rodar_b_llms.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/b_llms.log
esfriar() {
  $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(30)
while (t := temperatura()) is not None and t > 55:
    time.sleep(10)"
}
rodar() { echo "=== $* ($(date '+%F %T'))" >> $LOG
  $PY -W ignore scripts/e5_llm_integradora.py "$@" >> $LOG 2>&1 || echo "FALHA: $*" >> $LOG; esfriar; }

for llm in llama31_8b qwen25_7b llama32_3b gemma2_9b; do
  for vis in e3 convnext resnet50 vitb16 dinov2; do
    for div in validacao teste; do
      rodar --llm $llm --visual $vis --prompt P1_direto --divisao $div
    done
  done
done
# robustez do prompt (somente validacao)
for llm in qwen25_7b llama32_3b gemma2_9b; do
  rodar --llm $llm --visual e3 --prompt P2_raciocinio --divisao validacao
done
echo "B CONCLUIDO" >> $LOG
