#!/usr/bin/env bash
# Etapa C: few-shot (6 exemplos fixos do treino, probabilidades fora da amostra).
# 3 LLMs (Gemma 2 9B, Qwen2.5 7B, Llama 3.1 8B) x 2 agentes visuais (E3, ConvNeXt), P1_direto.
# Validacao primeiro; vai ao teste apenas onde few-shot > zero-shot na validacao.
# Uso (Git Bash, raiz do TCC): bash scripts/rodar_c_fewshot.sh
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python
LOG=resultados/logs/c_fewshot.log
esfriar() { $PY -c "
import sys, time; sys.path.insert(0, '.')
from agentes.termico import temperatura
time.sleep(30)
while (t := temperatura()) is not None and t > 55: time.sleep(10)"; }
log() { echo "=== $* ($(date '+%F %T'))" >> $LOG; }

for vis in e3 convnext; do
  if [ ! -f resultados/fewshot/exemplos_$vis.json ]; then
    log "preparar exemplos $vis"; $PY -W ignore scripts/c_fewshot_preparar.py --visual $vis >> $LOG 2>&1 || echo "FALHA: preparar $vis" >> $LOG; esfriar
  fi
done
log "teste rapido gemma few-shot"
$PY -W ignore scripts/e5_llm_integradora.py --llm gemma2_9b --visual e3 --prompt P1_direto --fewshot --divisao validacao --limite 3 >> $LOG 2>&1 \
  || echo "FALHA: teste rapido gemma fewshot" >> $LOG
esfriar
for llm in gemma2_9b qwen25_7b llama31_8b; do
  for vis in e3 convnext; do
    log "$llm $vis fewshot validacao"
    $PY -W ignore scripts/e5_llm_integradora.py --llm $llm --visual $vis --prompt P1_direto --fewshot --divisao validacao >> $LOG 2>&1 \
      || echo "FALHA: $llm $vis fewshot validacao" >> $LOG
    esfriar
  done
done
# decisao (validacao): few-shot vai ao teste se superar o zero-shot correspondente
$PY -W ignore - >> $LOG 2>&1 <<'EOF'
import sys, pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, '.')
from agentes.comum import CLASSES
pref = {"gemma2_9b": "e5_gemma2_9b_", "qwen25_7b": "e5_qwen25_7b_", "llama31_8b": "e5_llm_"}
with open("resultados/fewshot/decisao_teste.txt", "w") as fh:
    for llm, p in pref.items():
        for vis in ("e3", "convnext"):
            f = lambda t: (lambda d: f1_score(d.y_true, d.pred, labels=CLASSES, average="macro", zero_division=0))(
                pd.read_csv(f"resultados/predicoes/{t}_validacao.csv"))
            zs, fs = f(f"{p}P1_direto_{vis}"), f(f"{p}P1_direto_{vis}_fs6")
            vai = fs > zs
            print(f"DECISAO {llm} {vis}: zero-shot {zs:.3f} x few-shot {fs:.3f} -> {'TESTE' if vai else 'nao vai ao teste'}")
            if vai:
                fh.write(f"{llm} {vis}\n")
EOF
while read -r llm vis; do vis=${vis%$'\r'}  # arquivo gravado pelo Python no Windows (CRLF)
  [ -z "$llm" ] && continue
  log "$llm $vis fewshot teste"
  $PY -W ignore scripts/e5_llm_integradora.py --llm $llm --visual $vis --prompt P1_direto --fewshot --divisao teste >> $LOG 2>&1 \
    || echo "FALHA: $llm $vis fewshot teste" >> $LOG
  esfriar
done < resultados/fewshot/decisao_teste.txt
echo "C CONCLUIDO" >> $LOG
