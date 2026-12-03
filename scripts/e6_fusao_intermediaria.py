"""E6 - Referencia multimodal tradicional: fusao intermediaria CNN + metadados.

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e6_fusao_intermediaria.py [--semente 42] [--rapido]

Mesma receita de treino do E3 (fixada a priori, sem busca): aquecimento de 2
epocas so nas camadas novas (MLP de metadados + cabeca), depois rede inteira
com AdamW (backbone 1e-4, camadas novas 1e-3), cosseno, fp16, lote 32, entropia
cruzada com pesos balanceados e suavizacao 0.05, early stopping (paciencia 8)
pelo macro-F1 por imagem na validacao. Unidade de treino: imagem (os metadados
da lesao sao repetidos em cada imagem, como e usual nessa abordagem).
Saidas: modelos/e6_fusao_intermediaria_s<semente>.pt,
        resultados/predicoes/e6_fusao_intermediaria_s<semente>_{validacao,teste}.csv,
        resultados/metricas/e6_fusao_intermediaria_s<semente>_validacao.json, e6_historico_s<semente>.csv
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
from agentes.agente_multimodal import (  # noqa: E402
    CodificadorMetadados, DatasetImgMeta, FusaoIntermediaria, inferir_fusao,
)
from agentes.agente_visual import carregar_imagens, fixar_sementes, transf_avaliacao, transf_treino  # noqa: E402
from agentes.comum import (  # noqa: E402
    CLASSES, DIR_METRICAS, DIR_MODELOS, DIR_PREDICOES, carregar_divisao, garantir_dirs,
    info_ambiente, metricas_de_predicoes, montar_predicoes, resumo_linha, salvar_json,
)
from agentes.termico import GuardaTermica  # noqa: E402

CFG = dict(lote=32, epocas_aquecimento=2, epocas_max=40, paciencia=8, lr_novas=1e-3, lr_backbone=1e-4,
           weight_decay=1e-4, dropout=0.3, suavizacao_rotulos=0.05, amp=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--rapido", action="store_true")
    args = ap.parse_args()
    cfg = dict(CFG)
    if args.rapido:
        cfg.update(epocas_aquecimento=1, epocas_max=1)
    garantir_dirs()
    fixar_sementes(args.semente)
    disp = torch.device("cuda")
    tag = f"e6_fusao_intermediaria_s{args.semente}"

    dfs = {n: carregar_divisao(n) for n in ("treino", "validacao", "teste")}
    if args.rapido:
        dfs = {n: d.sample(96, random_state=0).reset_index(drop=True) for n, d in dfs.items()}
    cod = CodificadorMetadados().ajustar(dfs["treino"])  # ajustado so no treino
    meta = {n: cod.transformar(d) for n, d in dfs.items()}
    imgs = {n: carregar_imagens(d["caminho_abs"]) for n, d in dfs.items()}
    ytr = dfs["treino"]["y"].values

    pesos = len(ytr) / (6 * np.maximum(np.bincount(ytr, minlength=6), 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(pesos, dtype=torch.float32, device=disp),
                               label_smoothing=cfg["suavizacao_rotulos"])
    dl = torch.utils.data.DataLoader(
        DatasetImgMeta(imgs["treino"], meta["treino"], ytr, transf_treino()), batch_size=cfg["lote"],
        shuffle=True, drop_last=True, num_workers=0, generator=torch.Generator().manual_seed(args.semente))

    modelo = FusaoIntermediaria(cod.dim, len(CLASSES), cfg["dropout"]).to(disp)
    novas = list(modelo.meta.parameters()) + list(modelo.cabeca.parameters())
    backbone = list(modelo.cnn.parameters())
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])
    tf_av = transf_avaliacao()
    ck = DIR_MODELOS / f"{tag}{'_rapido' if args.rapido else ''}.pt"
    guarda = GuardaTermica()

    torch.cuda.reset_peak_memory_stats()
    hist, melhor_f1, melhor_ep, sem_melhora = [], -1.0, -1, 0
    t_ini = time.perf_counter()
    for ep in range(1, cfg["epocas_aquecimento"] + cfg["epocas_max"] + 1):
        if ep == 1:
            for p in backbone:
                p.requires_grad_(False)
            opt, sched = torch.optim.AdamW(novas, lr=cfg["lr_novas"], weight_decay=cfg["weight_decay"]), None
        if ep == cfg["epocas_aquecimento"] + 1:
            for p in backbone:
                p.requires_grad_(True)
            opt = torch.optim.AdamW([{"params": backbone, "lr": cfg["lr_backbone"]},
                                     {"params": novas, "lr": cfg["lr_novas"]}], weight_decay=cfg["weight_decay"])
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epocas_max"] * len(dl))
        fase = 1 if ep <= cfg["epocas_aquecimento"] else 2
        modelo.train()
        if fase == 1:
            modelo.cnn.eval()  # BatchNorm do backbone congelado no aquecimento
        t0, perda_tot, n = time.perf_counter(), 0.0, 0
        for x, m, y in dl:
            guarda.verificar()
            x, m, y = x.to(disp), m.to(disp), y.to(disp)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["amp"]):
                perda = crit(modelo(x, m), y)
            scaler.scale(perda).backward()
            scaler.step(opt)
            scaler.update()
            if sched:
                sched.step()
            perda_tot += perda.item() * len(y)
            n += len(y)
        t_ep = time.perf_counter() - t0
        pv = montar_predicoes(dfs["validacao"], inferir_fusao(modelo, imgs["validacao"], meta["validacao"], tf_av, disp))
        mv = metricas_de_predicoes(pv)["imagem"]
        hist.append({"epoca": ep, "fase": fase, "perda_treino": perda_tot / n, "val_macro_f1": mv["macro_f1"],
                     "val_bacc": mv["acuracia_balanceada"], "val_auroc": mv["auroc_macro_ovr"], "tempo_epoca_s": t_ep})
        marca = ""
        if mv["macro_f1"] > melhor_f1:
            melhor_f1, melhor_ep, sem_melhora, marca = mv["macro_f1"], ep, 0, " *"
            torch.save(modelo.state_dict(), ck)
        elif fase == 2:
            sem_melhora += 1
        print(f"ep {ep:02d} f{fase} perda={perda_tot/n:.4f} val macroF1={mv['macro_f1']:.3f} "
              f"bacc={mv['acuracia_balanceada']:.3f} ({t_ep:.1f}s){marca}", flush=True)
        if fase == 2 and sem_melhora >= cfg["paciencia"]:
            print(f"Early stopping na epoca {ep} (melhor: {melhor_ep})")
            break
    t_treino = time.perf_counter() - t_ini
    mem_treino = torch.cuda.max_memory_allocated() / 2**20

    modelo.load_state_dict(torch.load(ck, map_location=disp))
    preds, t_inf = {}, {}
    for nme in ("validacao", "teste"):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        preds[nme] = montar_predicoes(dfs[nme], inferir_fusao(modelo, imgs[nme], meta[nme], tf_av, disp))
        torch.cuda.synchronize(); t_inf[nme] = time.perf_counter() - t0
    if args.rapido:
        print("Teste rapido OK | pico treino MiB", round(mem_treino))
        ck.unlink(missing_ok=True)
        return
    for nme, p in preds.items():
        p.to_csv(DIR_PREDICOES / f"{tag}_{nme}.csv", index=False)
    pd.DataFrame(hist).to_csv(DIR_METRICAS / f"e6_historico_s{args.semente}.csv", index=False)
    met = metricas_de_predicoes(preds["validacao"])
    salvar_json({"experimento": "E6", "semente": args.semente, "configuracao": cfg, "dim_metadados": cod.dim,
                 "atributos_metadados": list(cod.ct.get_feature_names_out()),
                 "melhor_epoca": melhor_ep, "epocas_executadas": len(hist), "tempo_treino_total_s": t_treino,
                 "memoria_gpu_pico_mib_treino": mem_treino,
                 "tempo_inferencia_por_imagem_ms_lote64": 1000 * t_inf["validacao"] / len(preds["validacao"]),
                 "n_parametros": sum(p.numel() for p in modelo.parameters()), "termico": guarda.resumo(),
                 "metricas_validacao": met, "ambiente": info_ambiente()},
                DIR_METRICAS / f"{tag}_validacao.json")
    print(f"\nTreino {t_treino:.0f}s, melhor epoca {melhor_ep}, pico GPU {mem_treino:.0f} MiB")
    print("VAL imagem:", resumo_linha(met["imagem"]))
    print("VAL lesao :", resumo_linha(met["lesao"]))


if __name__ == "__main__":
    main()
