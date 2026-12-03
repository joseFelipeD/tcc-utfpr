#!/usr/bin/env bash
# Etapa D: validacao cruzada por paciente (5 particoes). Uma tarefa de GPU por vez.
# Uso (Git Bash, raiz do TCC): bash scripts/rodar_d_cv.sh   (retomavel por particao)
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/d_cv.log
esfriar() { $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(30)
while (t := temperatura()) is not None and t > 55: time.sleep(10)"; }
log() { echo "=== $* ($(date '+%F %T'))" >> $LOG; }

log "aguardando E8"
until grep -q "E8 CONCLUIDO" resultados/logs/e8_vlm.log 2>/dev/null; do sleep 30; done
esfriar
for k in 0 1 2 3 4; do
  if [ ! -f resultados/cv/f${k}_e4_produto_convnext_externa.csv ]; then
    log "agentes fold $k"; $PY -W ignore scripts/d_cv_agentes.py --fold $k >> $LOG 2>&1 || echo "FALHA: agentes fold $k" >> $LOG; esfriar
  fi
done
for par in "gemma2_9b convnext" "llama31_8b effnet"; do
  set -- $par
  for k in 0 1 2 3 4; do
    log "llm $1 $2 fold $k"; $PY -W ignore scripts/d_cv_llm.py --fold $k --llm $1 --visual $2 >> $LOG 2>&1 || echo "FALHA: llm $1 $2 fold $k" >> $LOG; esfriar
  done
done
$PY -W ignore scripts/d_cv_analise.py >> $LOG 2>&1 || echo "FALHA: analise" >> $LOG
echo "D CONCLUIDO" >> $LOG
