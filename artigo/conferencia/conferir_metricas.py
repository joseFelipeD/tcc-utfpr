"""Recalcula, a partir das predições salvas, as métricas citadas no artigo (somente leitura)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

RES = Path(sys.argv[1])
P = RES / "predicoes"
CV = RES / "cv"
C = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]


def met(df):
    y, p = df.y_true, df.pred
    out = dict(acc=accuracy_score(y, p), bacc=balanced_accuracy_score(y, p),
               f1=f1_score(y, p, labels=C, average="macro", zero_division=0))
    cols = [f"prob_{c}" for c in C]
    if all(c in df for c in cols):
        pr = df[cols].to_numpy()
        pr = pr / pr.sum(1, keepdims=True)
        out["auc"] = roc_auc_score(y, pr, labels=C, multi_class="ovr", average="macro")
    return out


def fmt(d):
    return "  ".join(f"{k}={v:.3f}" for k, v in d.items())


print("== Tabela 3 (teste) ==")
t3 = {
    "E1": "e1_clinico_base_teste.csv", "E2": "e2_visual_congelado_teste.csv",
    "E3": "e3_visual_finetuning_s42_teste.csv", "E4": "e4_ponderada_e3_teste.csv",
    "E5": "e5_llm_P1_direto_e3_teste.csv", "E5-MoMA M2": "e5_llm_MoMA_M2_e3_teste.csv",
    "E6 s42": "e6_fusao_intermediaria_s42_teste.csv", "E8": "e8_vlm_qwen25vl7b_teste.csv",
}
for k, f in t3.items():
    d = pd.read_csv(P / f)
    print(f"{k:12s} n={len(d)}  {fmt(met(d))}")

print("\n== Tabela 4 (teste, macro-F1) ==")
vis = {"EffNet": "e3", "ResNet": "resnet50", "ConvNeXt": "convnext", "ViT-B": "vitb16", "DINOv2": "dinov2"}
llms = {"Gemma 2 9B": "gemma2_9b_", "Qwen2.5 7B": "qwen25_7b_", "Llama 3.1 8B": "llm_", "Llama 3.2 3B": "llama32_3b_"}
for nome, pre in llms.items():
    v = [f1_score(*(lambda d: (d.y_true, d.pred))(pd.read_csv(P / f"e5_{pre}P1_direto_{s}_teste.csv")),
                  labels=C, average="macro", zero_division=0) for s in vis.values()]
    print(f"{nome:13s}", " ".join(f"{x:.3f}" for x in v), f"média={np.mean(v):.3f}")
for regra in ["media", "ponderada", "produto"]:
    v = [met(pd.read_csv(P / f"e4_{regra}_{s}_teste.csv"))["f1"] for s in vis.values()]
    print(f"fusão {regra:9s}", " ".join(f"{x:.3f}" for x in v))
vfile = {"e3": "e3_visual_finetuning_s42", "resnet50": "v_resnet50_ft_s42", "convnext": "v_convnext_tiny_ft_s42",
         "vitb16": "v_vit_b_16_ft_s42", "dinov2": "v_dinov2_vits14_ft_s42"}
v = [met(pd.read_csv(P / f"{vfile[s]}_teste.csv"))["f1"] for s in vis.values()]
print("visual isolado", " ".join(f"{x:.3f}" for x in v), f"média={np.mean(v):.3f}")
print("fusão produto ConvNeXt validação:", round(met(pd.read_csv(P / "e4_produto_convnext_validacao.csv"))["f1"], 3))
print("Gemma ConvNeXt validação:", round(met(pd.read_csv(P / "e5_gemma2_9b_P1_direto_convnext_validacao.csv"))["f1"], 3))

print("\n== Validação cruzada (macro-F1 agregado) ==")
nomes = sorted({f.name[3:] for f in CV.glob("f[0-9]_*_externa.csv")})
for n in nomes:
    d = pd.concat([pd.read_csv(CV / f"f{i}_{n}") for i in range(5)])
    print(f"{n:40s} n={len(d)} imgs_unicas={d.img_id.nunique()} f1={met(d)['f1']:.3f}")
