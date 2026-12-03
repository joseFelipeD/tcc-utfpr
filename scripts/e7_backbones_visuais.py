"""E7 - Comparacao de backbones visuais pre-treinados (congelado x fine-tuning).

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e7_backbones_visuais.py --backbone resnet50 --estrategia congelado
    .venv\\Scripts\\python scripts\\e7_backbones_visuais.py --backbone resnet50 --estrategia ft --semente 42
    (--rapido para teste de funcionamento)

Receitas identicas as do E2 (congelado: caracteristicas + StandardScaler +
regressao logistica balanceada, C escolhido na validacao) e do E3 (ft: 2 epocas
de aquecimento da cabeca, AdamW, cosseno, fp16, early stopping paciencia 8 pelo
macro-F1 de validacao), com lr de backbone e lote por familia (agentes/backbones.py).
Saidas: resultados/predicoes/v_<backbone>_<congelado|ft_s<semente>>_{validacao,teste}.csv
        resultados/metricas/v_<...>_validacao.json (+ historico para ft)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.agente_visual import (  # noqa: E402
    DatasetTensor, carregar_imagens, fixar_sementes, inferir, transf_avaliacao, transf_treino,
)
from agentes.backbones import BACKBONES, ModeloVisual, criar_extrator  # noqa: E402
from agentes.comum import (  # noqa: E402
    CLASSES, DIR_METRICAS, DIR_PREDICOES, SEMENTE, carregar_divisao, garantir_dirs, info_ambiente,
    metricas_de_predicoes, montar_predicoes, resumo_linha, salvar_json,
)
from agentes.termico import GuardaTermica  # noqa: E402

# Grade do E2 estendida para baixo (3e-5, 1e-4): no ResNet-50 congelado o otimo caiu no
# limite inferior (0,0003). Verificado que a extensao nao altera o E2 (C=0,003 continua o
# melhor na validacao). Aplicada igualmente a todos os backbones congelados do E7.
GRADE_C = [0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
CFG_FT = dict(epocas_aquecimento=2, epocas_max=40, paciencia=8, lr_cabeca=1e-3, weight_decay=1e-4,
              dropout=0.3, suavizacao_rotulos=0.05)


def congelado(nome, dfs, imgs, disp, rapido):
    m = criar_extrator(nome).to(disp)
    for p in m.parameters():
        p.requires_grad_(False)
    tf = transf_avaliacao()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    feats = {n: inferir(m, imgs[n], tf, disp) for n in imgs}
    torch.cuda.synchronize()
    t_ext = time.perf_counter() - t0
    mem = torch.cuda.max_memory_allocated() / 2**20
    del m
    torch.cuda.empty_cache()
    ytr = dfs["treino"]["diagnostic"].values
    busca, melhor = [], None
    for C in GRADE_C:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                                                 random_state=SEMENTE)).fit(feats["treino"], ytr)
        mv = metricas_de_predicoes(montar_predicoes(dfs["validacao"], clf.predict_proba(feats["validacao"])))["imagem"]
        busca.append({"C": C, "val_macro_f1": mv["macro_f1"]})
        if melhor is None or mv["macro_f1"] > melhor[0]:
            melhor = (mv["macro_f1"], C, clf)
    clf = melhor[2]
    n_tot = sum(len(v) for v in imgs.values())
    preds = {n: montar_predicoes(dfs[n], clf.predict_proba(feats[n])) for n in ("validacao", "teste")}
    info = {"C_escolhido": melhor[1], "busca_C": busca, "tempo_extracao_s": t_ext,
            "tempo_inferencia_por_imagem_ms": 1000 * t_ext / n_tot, "tempo_treino_total_s": t_ext,
            "memoria_gpu_pico_mib": mem}
    return preds, info


def finetuning(nome, dfs, imgs, disp, semente, rapido):
    b = BACKBONES[nome]
    cfg = dict(CFG_FT, lr_backbone=b["lr_backbone"], lote=b["lote"], acum=b["acum"])
    if rapido:
        cfg.update(epocas_aquecimento=1, epocas_max=1)
    ytr = dfs["treino"]["y"].values
    pesos = len(ytr) / (6 * np.maximum(np.bincount(ytr, minlength=6), 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32, device=disp),
                               label_smoothing=cfg["suavizacao_rotulos"])
    dl = torch.utils.data.DataLoader(DatasetTensor(imgs["treino"], ytr, transf_treino()), batch_size=cfg["lote"],
                                     shuffle=True, drop_last=True, num_workers=0,
                                     generator=torch.Generator().manual_seed(semente))
    modelo = ModeloVisual(nome, len(CLASSES), cfg["dropout"]).to(disp)
    cabeca, backbone = list(modelo.cabeca.parameters()), list(modelo.backbone.parameters())
    scaler = torch.amp.GradScaler()
    tf = transf_avaliacao()
    guarda = GuardaTermica()
    ck = Path(__file__).resolve().parents[1] / "modelos" / f"v_{nome}_ft_s{semente}.pt"

    def avaliar(n):
        logits = inferir(modelo, imgs[n], tf, disp, lote=64)
        return montar_predicoes(dfs[n], torch.softmax(torch.from_numpy(logits), 1).numpy())

    torch.cuda.reset_peak_memory_stats()
    hist, melhor_f1, melhor_ep, sem = [], -1.0, -1, 0
    t_ini = time.perf_counter()
    for ep in range(1, cfg["epocas_aquecimento"] + cfg["epocas_max"] + 1):
        if ep == 1:
            for p in backbone:
                p.requires_grad_(False)
            opt, sched = torch.optim.AdamW(cabeca, lr=cfg["lr_cabeca"], weight_decay=cfg["weight_decay"]), None
        if ep == cfg["epocas_aquecimento"] + 1:
            for p in backbone:
                p.requires_grad_(True)
            opt = torch.optim.AdamW([{"params": backbone, "lr": cfg["lr_backbone"]},
                                     {"params": cabeca, "lr": cfg["lr_cabeca"]}], weight_decay=cfg["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epocas_max"] * (len(dl) // cfg["acum"]))
        fase = 1 if ep <= cfg["epocas_aquecimento"] else 2
        modelo.train()
        t0, perda_tot, n = time.perf_counter(), 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(dl, 1):
            guarda.verificar()
            x, y = x.to(disp), y.to(disp)
            with torch.autocast("cuda", dtype=torch.float16):
                perda = crit(modelo(x), y)
            scaler.scale(perda / cfg["acum"]).backward()
            if i % cfg["acum"] == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if sched:
                    sched.step()
            perda_tot += perda.item() * len(y)
            n += len(y)
        pv = avaliar("validacao")
        mv = metricas_de_predicoes(pv)["imagem"]
        hist.append({"epoca": ep, "fase": fase, "perda_treino": perda_tot / n, "val_macro_f1": mv["macro_f1"],
                     "val_auroc": mv["auroc_macro_ovr"], "tempo_epoca_s": time.perf_counter() - t0})
        if mv["macro_f1"] > melhor_f1:
            melhor_f1, melhor_ep, sem = mv["macro_f1"], ep, 0
            torch.save(modelo.state_dict(), ck)
        elif fase == 2:
            sem += 1
        print(f"ep {ep:02d} f{fase} perda={perda_tot/n:.4f} val macroF1={mv['macro_f1']:.3f}", flush=True)
        if fase == 2 and sem >= cfg["paciencia"]:
            break
    t_treino = time.perf_counter() - t_ini
    mem = torch.cuda.max_memory_allocated() / 2**20
    modelo.load_state_dict(torch.load(ck, map_location=disp))
    torch.cuda.synchronize(); t0 = time.perf_counter()
    preds = {"validacao": avaliar("validacao")}
    torch.cuda.synchronize(); t_inf = time.perf_counter() - t0
    preds["teste"] = avaliar("teste")
    if rapido:
        ck.unlink(missing_ok=True)
    info = {"configuracao": cfg, "melhor_epoca": melhor_ep, "epocas_executadas": len(hist),
            "tempo_treino_total_s": t_treino, "memoria_gpu_pico_mib": mem,
            "tempo_inferencia_por_imagem_ms": 1000 * t_inf / len(preds["validacao"]),
            "n_parametros": sum(p.numel() for p in modelo.parameters()), "termico": guarda.resumo()}
    return preds, info, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=BACKBONES, required=True)
    ap.add_argument("--estrategia", choices=["congelado", "ft"], required=True)
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--rapido", action="store_true")
    a = ap.parse_args()
    garantir_dirs()
    fixar_sementes(a.semente)
    disp = torch.device("cuda")
    tag = f"v_{a.backbone}_" + ("congelado" if a.estrategia == "congelado" else f"ft_s{a.semente}")
    dfs = {n: carregar_divisao(n) for n in ("treino", "validacao", "teste")}
    if a.rapido:
        dfs = {n: d.sample(96, random_state=0).reset_index(drop=True) for n, d in dfs.items()}
    imgs = {n: carregar_imagens(d["caminho_abs"]) for n, d in dfs.items()}
    if a.estrategia == "congelado":
        preds, info = congelado(a.backbone, dfs, imgs, disp, a.rapido)
        hist = None
    else:
        preds, info, hist = finetuning(a.backbone, dfs, imgs, disp, a.semente, a.rapido)
    met = metricas_de_predicoes(preds["validacao"])
    print(f"[{tag}] VAL imagem:", resumo_linha(met["imagem"]))
    if a.rapido:
        print("Teste rapido OK | pico GPU MiB", round(info["memoria_gpu_pico_mib"]))
        return
    for n, p in preds.items():
        p.to_csv(DIR_PREDICOES / f"{tag}_{n}.csv", index=False)
    if hist:
        pd.DataFrame(hist).to_csv(DIR_METRICAS / f"{tag}_historico.csv", index=False)
    salvar_json({"experimento": "E7", "backbone": a.backbone, "estrategia": a.estrategia, "semente": a.semente,
                 **info, "metricas_validacao": met, "ambiente": info_ambiente()},
                DIR_METRICAS / f"{tag}_validacao.json")


if __name__ == "__main__":
    main()
