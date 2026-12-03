#!/usr/bin/env bash
# Fila apos o E7 (uma tarefa de GPU por vez, com resfriamento). Uso: bash scripts/rodar_fila_pos_e7.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/fila_pos_e7.log
esfriar() { $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(30)
while (t := temperatura()) is not None and t > 55: time.sleep(10)"; }
log() { echo "=== $* ($(date '+%F %T'))" >> $LOG; }

log "aguardando E7"
until grep -q "E7 CONCLUIDO" resultados/logs/e7.log; do sleep 30; done
esfriar

# 1) arquivar (nao apagar) resultados que serao substituidos
ARQ=resultados/arquivo_substituidos_e7
mkdir -p $ARQ
for b in resnet50 convnext_tiny vit_b_16 dinov2_vits14; do
  mv resultados/predicoes/v_${b}_congelado_* resultados/metricas/v_${b}_congelado_* $ARQ/ 2>/dev/null
done
mv resultados/predicoes/v_convnext_tiny_ft_s42_* resultados/metricas/v_convnext_tiny_ft_s42_* $ARQ/ 2>/dev/null
echo "congelados: grade de C estendida (3e-5, 1e-4). convnext_tiny ft s42: tempo de treino contaminado por ~1 min de treino concorrente de outra sessao (19:32-19:33 de 21/11)." > $ARQ/MOTIVO.txt
log "arquivados em $ARQ"

# 2) congelados com grade estendida
for b in resnet50 convnext_tiny vit_b_16 dinov2_vits14; do
  log "congelado $b"; $PY -W ignore scripts/e7_backbones_visuais.py --backbone $b --estrategia congelado >> $LOG 2>&1 || echo "FALHA: congelado $b" >> $LOG; esfriar
done
# 3) repeticao do ConvNeXt s42 (tempo limpo)
log "convnext ft s42 (repeticao)"
$PY -W ignore scripts/e7_backbones_visuais.py --backbone convnext_tiny --estrategia ft --semente 42 >> $LOG 2>&1 || echo "FALHA: convnext s42" >> $LOG
esfriar
# 4) fusao simples para todos os agentes visuais (CPU)
log "E4 fusao"; $PY -W ignore scripts/e4_fusao_simples.py >> $LOG 2>&1 || echo "FALHA: E4" >> $LOG
$PY -W ignore scripts/e7_resumo.py >> $LOG 2>&1
# 5) teste rapido do Gemma 2 9B (memoria/template)
log "gemma teste rapido"
$PY -W ignore scripts/e5_llm_integradora.py --llm gemma2_9b --visual e3 --prompt P1_direto --divisao validacao --limite 3 >> $LOG 2>&1 \
  || echo "FALHA: gemma teste rapido" >> $LOG
esfriar
echo "FILA POS-E7 PRONTA; iniciando etapa B" >> $LOG
# 6) etapa B
bash scripts/rodar_b_llms.sh
echo "FILA CONCLUIDA" >> $LOG
