"""E5-MoMA - integracao em dois estagios inspirada no MoMA (Gao et al., 2025).

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e5_moma_dois_estagios.py --visual e3 --divisao validacao
    .venv\\Scripts\\python scripts\\e5_moma_dois_estagios.py --visual e3 --divisao validacao --limite 5

Estagio 1 - AGREGADOR (zero-shot, texto livre, <=320 tokens): recebe o mesmo
    texto estruturado do E5 (informacao clinica + probabilidades dos agentes)
    e escreve um resumo unificado, com prompt adaptado do agregador do MoMA.
Estagio 2 - PREDITOR (zero-shot, JSON restrito por esquema):
    M1: recebe SOMENTE o resumo do agregador (fiel ao MoMA, em que o preditor
        le apenas o meta-resumo);
    M2: recebe o resumo + o texto estruturado original.
Diferenca em relacao ao MoMA: o preditor do MoMA e ajustado com LoRA; aqui e
zero-shot (o escopo do TCC exclui fine-tuning da LLM).

Saidas: resultados/llm_brutos/e5_moma_agregador_<visual>_<divisao>.jsonl,
        resultados/llm_brutos/e5_llm_MoMA_M{1,2}_<visual>_<divisao>.jsonl,
        resultados/predicoes/e5_llm_MoMA_M{1,2}_<visual>_<divisao>.csv,
        resultados/metricas/e5_llm_MoMA_M{1,2}_<visual>_<divisao>.json
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes import llm_integradora as llm  # noqa: E402
from agentes.comum import (  # noqa: E402
    DIR_METRICAS, DIR_PREDICOES, DIR_RESULTADOS, carregar_divisao, info_ambiente,
    metricas_de_predicoes, resumo_linha, salvar_json,
)
from agentes.estruturacao_textual import VERSAO_FORMATO, montar_casos  # noqa: E402
from agentes.termico import GuardaTermica, temperatura  # noqa: E402

VISUAIS = {"e2": ("e2_visual_congelado", "EfficientNet-B0, frozen features + logistic regression"),
           "e3": ("e3_visual_finetuning_s42", "EfficientNet-B0, fine-tuned")}
CLINICO = "e1_clinico_base"
MAX_TOKENS_AGREGADOR = 512  # mesmo valor do MoMA (MAX_NEW_TOKENS_SUMMARY)
DIR_BRUTO = DIR_RESULTADOS / "llm_brutos"


def ler_jsonl(arq: Path) -> dict:
    """Le registros ja feitos; descarta falhas de infraestrutura (serao refeitas)."""
    feitos = {}
    if arq.exists():
        manter = []
        for linha in arq.read_text(encoding="utf-8").splitlines():
            r = json.loads(linha)
            if str(r.get("erro") or "").startswith("falha_requisicao"):
                with open(DIR_BRUTO / "falhas_infraestrutura.log", "a", encoding="utf-8") as fl:
                    fl.write(f"{arq.name}\t{linha}\n")
                continue
            feitos[r["img_id"]] = r
            manter.append(linha)
        arq.write_text("".join(l + "\n" for l in manter), encoding="utf-8")
    return feitos


def executar(arq, casos, fazer, guarda, srv):
    feitos = ler_jsonl(arq)
    pend = casos[~casos["img_id"].isin(feitos)]
    print(f"  {arq.name}: {len(pend)} pendentes de {len(casos)}", flush=True)
    seguidas = 0
    with open(arq, "a", encoding="utf-8") as fh:
        for i, (_, c) in enumerate(pend.iterrows(), 1):
            guarda.verificar()
            if srv.proc.poll() is not None:
                raise RuntimeError("llama-server encerrou; execute novamente para retomar")
            reg = {"img_id": c["img_id"]}
            try:
                reg.update(fazer(c))
            except Exception as e:
                reg["erro"] = f"falha_requisicao: {e}"
            fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
            fh.flush()
            feitos[c["img_id"]] = reg
            seguidas = seguidas + 1 if str(reg.get("erro") or "").startswith("falha_requisicao") else 0
            if seguidas >= 3:
                raise RuntimeError("3 falhas de requisicao seguidas; interrompendo (retomavel)")
            if i % 25 == 0 or i == len(pend):
                print(f"    {i}/{len(pend)} lat={reg.get('latencia_s', 0):.2f}s GPU={temperatura()}C", flush=True)
    return feitos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visual", choices=VISUAIS, default="e3")
    ap.add_argument("--divisao", choices=["validacao", "teste"], default="validacao")
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--pausa", type=float, default=0.5)
    args = ap.parse_args()
    DIR_BRUTO.mkdir(parents=True, exist_ok=True)
    nome_vis, desc_vis = VISUAIS[args.visual]
    suf = f"_lim{args.limite}" if args.limite else ""

    df = carregar_divisao(args.divisao)
    casos = montar_casos(df, pd.read_csv(DIR_PREDICOES / f"{CLINICO}_{args.divisao}.csv"),
                         pd.read_csv(DIR_PREDICOES / f"{nome_vis}_{args.divisao}.csv"), desc_vis)
    if args.limite:
        casos = casos.head(args.limite)
    salvar_json({"versao_agregador": llm.VERSAO_AGREGADOR_MOMA,
                 "prompt_agregador": llm.PROMPT_AGREGADOR_MOMA, "prompt_preditor": llm.PROMPT_PREDITOR_MOMA,
                 "max_tokens_agregador": MAX_TOKENS_AGREGADOR, "esquema_json": llm.esquema("P1_direto"),
                 "formato_texto": VERSAO_FORMATO, "exemplo_entrada": casos["texto"].iloc[0]},
                DIR_BRUTO / f"e5_moma_{args.visual}_prompt.json")

    arq_ag = DIR_BRUTO / f"e5_moma_agregador_{args.visual}{suf}_{args.divisao}.jsonl"
    arqs_pr = {m: DIR_BRUTO / f"e5_llm_MoMA_{m}_{args.visual}{suf}_{args.divisao}.jsonl" for m in ("M1", "M2")}
    guarda = GuardaTermica(pausa_fixa=args.pausa)

    def agregar(c):
        r = llm.consultar(llm.PROMPT_AGREGADOR_MOMA, c["texto"], "texto_livre", gramatica=False,
                          max_tokens=MAX_TOKENS_AGREGADOR)
        r["resumo"] = r.pop("conteudo").strip()
        r["erro"] = None if r["resumo"] else "resumo_vazio"
        return r

    with llm.ServidorLlama(log=DIR_BRUTO / "llama_server.log") as srv:
        print(f"Servidor pronto em {srv.t_carga:.0f}s")
        print("Estagio 1 (agregador)")
        resumos = executar(arq_ag, casos, agregar, guarda, srv)
        res_por_img = {k: v.get("resumo") or "" for k, v in resumos.items()}
        for m, arq in arqs_pr.items():
            def prever(c, m=m):
                entrada = f"## Unified summary (aggregator agent)\n{res_por_img[c['img_id']]}\n"
                if m == "M2":
                    entrada += "\n" + c["texto"]
                r = llm.consultar(llm.PROMPT_PREDITOR_MOMA, entrada, "P1_direto", gramatica=True)
                d, conf, just, erro = llm.validar(r["conteudo"])
                r.update({"diagnostico": d, "confianca": conf, "justificativa": just, "erro": erro})
                return r
            print(f"Estagio 2 (preditor {m})")
            executar(arq, casos, prever, guarda, srv)
    termico = guarda.resumo()

    base = df.set_index("img_id").loc[casos["img_id"]]
    lat_ag = pd.Series([resumos[i].get("latencia_s") for i in casos["img_id"]], dtype=float)
    for m, arq in arqs_pr.items():
        feitos = ler_jsonl(arq)
        regs = pd.DataFrame([feitos[i] for i in casos["img_id"]])
        tag = f"e5_llm_MoMA_{m}_{args.visual}{suf}"
        pred = pd.DataFrame({"img_id": casos["img_id"].values, "patient_id": base["patient_id"].values,
                             "lesao_id": base["lesao_id"].values, "y_true": base["diagnostic"].values,
                             "pred": regs["diagnostico"].fillna("INVALIDA").values,
                             "confianca": regs["confianca"].values, "erro": regs["erro"].values,
                             "justificativa": regs["justificativa"].values,
                             "resumo_agregador": [res_por_img[i] for i in casos["img_id"]]})
        pred.to_csv(DIR_PREDICOES / f"{tag}_{args.divisao}.csv", index=False)
        lat_total = lat_ag.values + regs["latencia_s"].astype(float).values
        n_inv = int((pred["pred"] == "INVALIDA").sum())
        resumo = {
            "experimento": "E5-MoMA", "tag": tag, "divisao": args.divisao, "visual": nome_vis,
            "preditor": m, "modelo": llm.MODELO_GGUF.name, "n_casos": len(pred),
            "n_invalidas": n_inv, "taxa_invalidas": n_inv / len(pred),
            "resumos_vazios": int(sum(1 for i in casos["img_id"] if not res_por_img[i])),
            "erros": pred["erro"].dropna().value_counts().to_dict(),
            "latencia_media_s": float(pd.Series(lat_total).mean()),
            "latencia_agregador_media_s": float(lat_ag.mean()),
            "tokens_resumo_medio": float(pd.Series([resumos[i].get("tokens_saida") for i in casos["img_id"]], dtype=float).mean()),
            "termico": termico, "ambiente": info_ambiente(),
        }
        if args.divisao == "validacao":
            resumo["metricas_validacao"] = metricas_de_predicoes(pred, com_probs=False)
            print(f"[{m}] VAL imagem:", resumo_linha(resumo["metricas_validacao"]["imagem"]))
        salvar_json(resumo, DIR_METRICAS / f"{tag}_{args.divisao}.json")
        print(f"[{m}] Invalidas: {n_inv}; latencia media total {resumo['latencia_media_s']:.2f}s; "
              f"predicoes: {pred['pred'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
