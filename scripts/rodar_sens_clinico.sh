#!/usr/bin/env bash
# Sensibilidade ao agente clinico (decisao do usuario: rodar a grade completa).
# 4 LLMs x 5 agentes visuais (FT s42) x 2 agentes clinicos alternativos (XGBoost, CatBoost do E1c)
# x validacao e teste = 80 execucoes; prompt P1_direto fixo. Retomavel. Comeca apos a CV (etapa D).
# Uso (Git Bash, raiz do TCC): bash scripts/rodar_sens_clinico.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/sens_clinico.log
esfriar() { $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(30)
while (t := temperatura()) is not None and t > 55: time.sleep(10)"; }
echo "=== aguardando CV ($(date '+%F %T'))" >> $LOG
until grep -q "D CONCLUIDO" resultados/logs/d_cv.log 2>/dev/null; do sleep 30; done
esfriar
for llm in gemma2_9b llama31_8b qwen25_7b llama32_3b; do
  for vis in e3 convnext resnet50 vitb16 dinov2; do
    for cli in xgboost catboost; do
      for div in validacao teste; do
        echo "=== $llm $vis $cli $div ($(date '+%F %T'))" >> $LOG
        $PY -W ignore scripts/e5_llm_integradora.py --llm $llm --visual $vis --clinico $cli --prompt P1_direto --divisao $div >> $LOG 2>&1 \
          || echo "FALHA: $llm $vis $cli $div" >> $LOG
        esfriar
      done
    done
  done
done
echo "SENS CONCLUIDO" >> $LOG
