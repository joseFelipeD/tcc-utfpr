"""E3 - Agente visual com ajuste fino (fine-tuning) da EfficientNet-B0.

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e3_visual_finetuning.py                 # semente 42
    .venv\\Scripts\\python scripts\\e3_visual_finetuning.py --semente 7     # repeticao
    .venv\\Scripts\\python scripts\\e3_visual_finetuning.py --rapido        # teste de funcionamento

Protocolo (parametros fixados a priori, sem busca no teste):
- Pesos iniciais: ImageNet-1k (torchvision). Nova camada: Dropout(0.3)+Linear(1280,6).
- Fase 1 (aquecimento): 2 epocas treinando apenas a camada nova (lr 1e-3).
- Fase 2: toda a rede, AdamW (lr backbone 1e-4, cabeca 1e-3, weight decay 1e-4),
  agenda cosseno ate EPOCAS_MAX, precisao mista fp16, lote 32.
- Perda: entropia cruzada com pesos de classe "balanced" (calculados no treino)
  e suavizacao de rotulos 0.05.
- Aumento de dados: recorte aleatorio redimensionado, espelhamentos, rotacao e
  variacao de cor (ver agentes/agente_visual.py).
- Early stopping: paciencia de 8 epocas sobre o macro-F1 POR IMAGEM na validacao;
  o melhor checkpoint e salvo e usado para gerar as predicoes.
- Saidas:
    modelos/e3_effnetb0_ft_s<semente>.pt
    resultados/predicoes/e3_visual_finetuning_s<semente>_{validacao,teste}.csv
    resultados/metricas/e3_visual_finetuning_s<semente>_validacao.json
    resultados/metricas/e3_historico_s<semente>.csv
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes.agente_visual import (  # noqa: E402
    DatasetTensor, carregar_imagens, efficientnet_b0, fixar_sementes, inferir,
    transf_avaliacao, transf_treino,
)
from agentes.termico import GuardaTermica  # noqa: E402
from agentes.comum import (  # noqa: E402
    CLASSES, DIR_METRICAS, DIR_MODELOS, DIR_PREDICOES, carregar_divisao, garantir_dirs,
    info_ambiente, metricas_de_predicoes, montar_predicoes, resumo_linha, salvar_json,
)

CFG = dict(lote=32, epocas_aquecimento=2, epocas_max=40, paciencia=8,
           lr_cabeca=1e-3, lr_backbone=1e-4, weight_decay=1e-4, dropout=0.3,
           suavizacao_rotulos=0.05, amp=True)


def avaliar(modelo, imgs, df, tf, disp):
    logits = inferir(modelo, imgs, tf, disp, lote=64)
    probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
    return montar_predicoes(df, probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    cfg = dict(CFG)
    if args.rapido:
        cfg.update(epocas_aquecimento=1, epocas_max=2)
    garantir_dirs()
    fixar_sementes(args.semente)
    disp = torch.device("cuda")
    tag = f"s{args.semente}"

    dfs = {n: carregar_divisao(n) for n in ("treino", "validacao", "teste")}
    if args.rapido:
        dfs = {n: d.sample(96, random_state=0).reset_index(drop=True) for n, d in dfs.items()}
    imgs = {n: carregar_imagens(d["caminho_abs"]) for n, d in dfs.items()}
    ytr = dfs["treino"]["y"].values

    contagem = np.bincount(ytr, minlength=6).astype(float)
    pesos = len(ytr) / (6 * np.maximum(contagem, 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32, device=disp),
                               label_smoothing=cfg["suavizacao_rotulos"])

    gerador = torch.Generator().manual_seed(args.semente)
    dl = torch.utils.data.DataLoader(
        DatasetTensor(imgs["treino"], ytr, transf_treino()), batch_size=cfg["lote"],
        shuffle=True, drop_last=True, num_workers=0, generator=gerador)

    modelo = efficientnet_b0(len(CLASSES), cfg["dropout"]).to(disp)
    cabeca = list(modelo.classifier.parameters())
    backbone = [p for n, p in modelo.named_parameters() if not n.startswith("classifier")]
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])
    tf_av = transf_avaliacao()
    ck = DIR_MODELOS / f"e3_effnetb0_ft_{tag}{'_rapido' if args.rapido else ''}.pt"

    torch.cuda.reset_peak_memory_stats()
    guarda = GuardaTermica()  # adicionada apos desligamento por superaquecimento
    historico, melhor_f1, melhor_ep, sem_melhora = [], -1.0, -1, 0
    total_ep = cfg["epocas_aquecimento"] + cfg["epocas_max"]
    t_ini = time.perf_counter()
    for ep in range(1, total_ep + 1):
        if ep == 1:  # fase 1: apenas a cabeca
            for p in backbone:
                p.requires_grad_(False)
            opt = torch.optim.AdamW(cabeca, lr=cfg["lr_cabeca"], weight_decay=cfg["weight_decay"])
            sched = None
        if ep == cfg["epocas_aquecimento"] + 1:  # fase 2: rede inteira
            for p in backbone:
                p.requires_grad_(True)
            opt = torch.optim.AdamW([
                {"params": backbone, "lr": cfg["lr_backbone"]},
                {"params": cabeca, "lr": cfg["lr_cabeca"]},
            ], weight_decay=cfg["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epocas_max"] * len(dl))
        fase = 1 if ep <= cfg["epocas_aquecimento"] else 2

        modelo.train()
        t0, perda_tot, n = time.perf_counter(), 0.0, 0
        for x, y in dl:
            guarda.verificar()
            x, y = x.to(disp, non_blocking=True), y.to(disp, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
                perda = crit(modelo(x), y)
            scaler.scale(perda).backward()
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            perda_tot += perda.item() * len(y)
            n += len(y)
        t_ep = time.perf_counter() - t0

        pv = avaliar(modelo, imgs["validacao"], dfs["validacao"], tf_av, disp)
        m = metricas_de_predicoes(pv)["imagem"]
        historico.append({"epoca": ep, "fase": fase, "perda_treino": perda_tot / n,
                          "val_macro_f1": m["macro_f1"], "val_bacc": m["acuracia_balanceada"],
                          "val_acc": m["acuracia"], "val_auroc": m["auroc_macro_ovr"],
                          "tempo_epoca_s": t_ep})
        marca = ""
        if m["macro_f1"] > melhor_f1:
            melhor_f1, melhor_ep, sem_melhora = m["macro_f1"], ep, 0
            torch.save(modelo.state_dict(), ck)
            marca = " *"
        elif fase == 2:
            sem_melhora += 1
        print(f"ep {ep:02d} f{fase} perda={perda_tot/n:.4f} val macroF1={m['macro_f1']:.3f} "
              f"bacc={m['acuracia_balanceada']:.3f} AUROC={m['auroc_macro_ovr']:.3f} ({t_ep:.1f}s){marca}",
              flush=True)
        if fase == 2 and sem_melhora >= cfg["paciencia"]:
            print(f"Early stopping na epoca {ep} (melhor: {melhor_ep})")
            break
    t_treino = time.perf_counter() - t_ini
    mem_pico_treino = torch.cuda.max_memory_allocated() / 2**20

    modelo.load_state_dict(torch.load(ck, map_location=disp))
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    preds, t_inf = {}, {}
    for n in ("validacao", "teste"):
        t0 = time.perf_counter()
        preds[n] = avaliar(modelo, imgs[n], dfs[n], tf_av, disp)
        torch.cuda.synchronize()
        t_inf[n] = time.perf_counter() - t0
    mem_pico_inf = torch.cuda.max_memory_allocated() / 2**20
    # latencia unitaria (lote 1), media de 50 imagens
    x1 = imgs["validacao"][:50]
    inferir(modelo, x1[:5], tf_av, disp, lote=1)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    inferir(modelo, x1, tf_av, disp, lote=1)
    torch.cuda.synchronize(); lat1 = 1000 * (time.perf_counter() - t0) / len(x1)

    if args.rapido:
        print("Teste rapido OK. pico treino MiB:", round(mem_pico_treino), "| val:",
              resumo_linha(metricas_de_predicoes(preds["validacao"])["imagem"]))
        ck.unlink(missing_ok=True)
        return

    for n, p in preds.items():
        p.to_csv(DIR_PREDICOES / f"e3_visual_finetuning_{tag}_{n}.csv", index=False)
    pd.DataFrame(historico).to_csv(DIR_METRICAS / f"e3_historico_{tag}.csv", index=False)
    met = metricas_de_predicoes(preds["validacao"])
    salvar_json({
        "experimento": "E3", "semente": args.semente, "configuracao": cfg,
        "pesos_classe": dict(zip(CLASSES, pesos.round(4).tolist())),
        "melhor_epoca": melhor_ep, "epocas_executadas": len(historico),
        "tempo_treino_total_s": t_treino,
        "tempo_medio_epoca_s": float(np.mean([h["tempo_epoca_s"] for h in historico])),
        "memoria_gpu_pico_mib_treino": mem_pico_treino,
        "memoria_gpu_pico_mib_inferencia": mem_pico_inf,
        "tempo_inferencia_por_imagem_ms_lote64": 1000 * t_inf["validacao"] / len(preds["validacao"]),
        "latencia_inferencia_ms_lote1": lat1,
        "n_parametros": sum(p.numel() for p in modelo.parameters()),
        "termico": guarda.resumo(),
        "obs_tempo": "tempo_treino_total_s inclui eventuais pausas termicas (ver termico.tempo_pausado_s)",
        "metricas_validacao": met, "ambiente": info_ambiente(),
    }, DIR_METRICAS / f"e3_visual_finetuning_{tag}_validacao.json")
    print(f"\nTreino {t_treino:.0f}s, melhor epoca {melhor_ep}, pico GPU treino {mem_pico_treino:.0f} MiB, "
          f"latencia lote1 {lat1:.2f} ms")
    print("VAL imagem:", resumo_linha(met["imagem"]))
    print("VAL lesao :", resumo_linha(met["lesao"]))


if __name__ == "__main__":
    main()
