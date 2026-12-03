"""Conta as consultas às LLMs nos registros brutos (somente leitura)."""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

RES = Path(sys.argv[1])
CLASSES = {"ACK", "BCC", "MEL", "NEV", "SCC", "SEK"}

grupos = defaultdict(lambda: [0, 0, 0])  # registros, inválidas, ids únicos
detalhe = []
for f in sorted(RES.rglob("*.jsonl")):
    rel = f.relative_to(RES).as_posix()
    if "arquivo_" in rel:
        g = "arquivado"
    elif "agregador" in rel:
        g = "agregador (não classifica)"
    elif re.search(r"_lim\d", rel):
        g = "teste curto (lim)"
    elif rel.startswith("cv/"):
        g = "validacao cruzada"
    elif "e8_vlm" in rel:
        g = "E8"
    elif "MoMA" in rel:
        g = "E5-MoMA preditor"
    elif "fs6" in rel:
        g = "few-shot"
    elif re.search(r"_(cxgb|ccat)_", rel):
        g = "sensibilidade"
    else:
        g = "E5 / grade"
    n = inval = 0
    ids = set()
    for linha in f.read_text(encoding="utf-8").splitlines():
        if not linha.strip():
            continue
        r = json.loads(linha)
        n += 1
        ids.add(r.get("img_id"))
        d = r.get("diagnostico")
        if g != "agregador (não classifica)" and (r.get("erro") or d not in CLASSES):
            inval += 1
    dup = n - len(ids)
    grupos[g][0] += n
    grupos[g][1] += inval
    grupos[g][2] += dup
    detalhe.append((g, rel, n, inval, dup))

for g, (n, i, d) in sorted(grupos.items()):
    print(f"{g:30s} registros={n:6d} invalidas={i:4d} duplicados={d}")
classif = [g for g in grupos if g not in ("arquivado", "agregador (não classifica)", "teste curto (lim)")]
print("classificação (sem arquivados/agregador/lim):", sum(grupos[g][0] for g in classif),
      "inválidas:", sum(grupos[g][1] for g in classif))
print("com teste curto:", sum(grupos[g][0] for g in classif) + grupos["teste curto (lim)"][0])
for x in detalhe:
    if x[3] or x[4]:
        print("ATENCAO", x)
