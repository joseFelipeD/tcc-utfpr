#!/usr/bin/env bash
# Executa todas as variantes do E5 na VALIDACAO (selecao de prompt), uma por vez,
# com resfriamento da GPU entre execucoes. Retomavel (pula casos ja respondidos).
# Uso (Git Bash, na raiz do TCC):  bash scripts/e5_selecao_validacao.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/e5_selecao_validacao.log
esfriar() {
  $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(30)
while (t := temperatura()) is not None and t > 55:
    time.sleep(10)
print('  [termico] GPU', temperatura(), 'C - iniciando proxima execucao', flush=True)"
}
for v in e3 e2; do
  for p in P1_direto P2_raciocinio; do
    for d in "" "--desempenho"; do
      $PY -W ignore scripts/e5_llm_integradora.py --visual $v --prompt $p $d --divisao validacao >> $LOG 2>&1 \
        || echo "FALHA: $v $p $d" >> $LOG
      esfriar >> $LOG 2>&1
    done
  done
done
echo "SELECAO CONCLUIDA" >> $LOG
