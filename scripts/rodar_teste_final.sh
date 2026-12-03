#!/usr/bin/env bash
# Execucoes no TESTE das variantes escolhidas na validacao + repeticoes do E3.
# Uso (Git Bash, raiz do TCC): bash scripts/rodar_teste_final.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/teste_final.log
esfriar() {
  $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(30)
while (t := temperatura()) is not None and t > 55:
    time.sleep(10)
print('  [termico] GPU', temperatura(), 'C', flush=True)"
}
etapa() { echo "=== $* ($(date '+%F %T'))" >> $LOG; "$@" >> $LOG 2>&1 || echo "FALHA: $*" >> $LOG; esfriar >> $LOG 2>&1; }

etapa $PY -W ignore scripts/e5_llm_integradora.py --visual e3 --prompt P1_direto --divisao teste
etapa $PY -W ignore scripts/e5_llm_integradora.py --visual e2 --prompt P1_direto --divisao teste
etapa $PY -W ignore scripts/e5_moma_dois_estagios.py --visual e3 --divisao teste
etapa $PY -W ignore scripts/e3_visual_finetuning.py --semente 7
etapa $PY -W ignore scripts/e3_visual_finetuning.py --semente 123
echo "TESTE FINAL CONCLUIDO" >> $LOG
