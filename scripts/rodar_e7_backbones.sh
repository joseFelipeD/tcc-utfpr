#!/usr/bin/env bash
# Bloco 1: E7 - 4 novos backbones x (congelado + fine-tuning com 3 sementes). Retomavel:
# pula execucoes cujas predicoes de teste ja existem.  Uso: bash scripts/rodar_e7_backbones.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/e7_backbones.log
esfriar() { $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(20)
while (t := temperatura()) is not None and t > 55: time.sleep(10)"; }
for b in resnet50 convnext_tiny dinov2_vits14 vit_b_16; do
  for job in "congelado:congelado" "ft:ft_s42" "ft:ft_s7" "ft:ft_s123"; do
    e=${job%%:*}; tag=v_${b}_${job##*:}; s=${tag##*_s}; [ "$e" = congelado ] && s=42
    if [ -f resultados/predicoes/${tag}_teste.csv ]; then continue; fi
    echo "=== $tag ($(date '+%T'))" >> $LOG
    $PY -W ignore scripts/e7_backbones_visuais.py --backbone $b --estrategia $e --semente $s >> $LOG 2>&1 \
      || echo "FALHA: $tag" >> $LOG
    esfriar
  done
done
echo "BLOCO1 CONCLUIDO $(date '+%T')" >> $LOG
