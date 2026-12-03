#!/usr/bin/env bash
# E7 completo: 4 backbones x (congelado + fine-tuning com 3 sementes), com resfriamento.
# Uso (Git Bash, raiz do TCC): bash scripts/rodar_e7.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/e7.log
esfriar() {
  $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(20)
while (t := temperatura()) is not None and t > 55:
    time.sleep(10)"
}
etapa() { echo "=== $* ($(date '+%F %T'))" >> $LOG; $PY -W ignore scripts/e7_backbones_visuais.py "$@" >> $LOG 2>&1 || echo "FALHA: $*" >> $LOG; esfriar; }
BB="resnet50 convnext_tiny vit_b_16 dinov2_vits14"
for b in $BB; do etapa --backbone $b --estrategia congelado; done
for s in 42 7 123; do for b in $BB; do etapa --backbone $b --estrategia ft --semente $s; done; done
echo "E7 CONCLUIDO" >> $LOG
