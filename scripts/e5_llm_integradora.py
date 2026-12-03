"""E5 - Arquitetura multimodal completa com LLM integradora.

Execucao (raiz do TCC), exemplos:
    .venv\\Scripts\\python scripts\\e5_llm_integradora.py --visual e3 --prompt P1_direto --divisao validacao
    .venv\\Scripts\\python scripts\\e5_llm_integradora.py --visual e3 --prompt P1_direto --divisao validacao --limite 10
    .venv\\Scripts\\python scripts\\e5_llm_integradora.py --visual e3 --prompt P1_direto --desempenho --divisao teste

Fluxo: le as predicoes JA SALVAS dos agentes (E1 base + E2 ou E3) -> estrutura
o texto de cada imagem -> consulta o llama-server (iniciado por este script;
a CNN nao fica na GPU) -> valida JSON e classe -> salva respostas brutas,
predicoes e metricas.

Respostas invalidas/falhas: registradas em 'erro' e com pred="INVALIDA",
contadas como erro nas metricas. O script pode ser retomado (pula img_id ja
respondidos no arquivo .jsonl bruto).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes import llm_integradora as llm  # noqa: E402
from agentes.comum import (  # noqa: E402
    CLASSES, DIR_METRICAS, DIR_PREDICOES, DIR_RESULTADOS, carregar_divisao, info_ambiente,
    metricas_de_predicoes, resumo_linha, salvar_json,
)
from agentes.estruturacao_textual import VERSAO_FORMATO, montar_casos  # noqa: E402
from agentes.termico import GuardaTermica, temperatura  # noqa: E402

VISUAIS = {"e2": ("e2_visual_congelado", "EfficientNet-B0, frozen features + logistic regression"),
           "e3": ("e3_visual_finetuning_s42", "EfficientNet-B0, fine-tuned"),
           # E7: demais backbones com fine-tuning (semente 42)
           "resnet50": ("v_resnet50_ft_s42", "ResNet-50, fine-tuned"),
           "convnext": ("v_convnext_tiny_ft_s42", "ConvNeXt-Tiny, fine-tuned"),
           "vitb16": ("v_vit_b_16_ft_s42", "ViT-B/16, fine-tuned"),
           "dinov2": ("v_dinov2_vits14_ft_s42", "DINOv2 ViT-S/14, fine-tuned")}
CLINICO = "e1_clinico_base"
# Sensibilidade ao agente clinico (E1c): troca apenas a ORIGEM das probabilidades clinicas.
# O texto (prompt fixo e formato v1, que dizem "Random Forest") e mantido identico de proposito,
# para que a unica diferenca entre as condicoes sejam as probabilidades.
CLINICOS = {"rf": ("e1_clinico_base", ""), "xgboost": ("e1c_xgboost", "_cxgb"), "catboost": ("e1c_catboost", "_ccat")}


def memoria_gpu_mib():
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
    except Exception:
        return None


def recall_validacao(nome_pred):
    p = pd.read_csv(DIR_PREDICOES / f"{nome_pred}_validacao.csv")
    m = metricas_de_predicoes(p)["imagem"]["por_classe"]
    return {c: m[c]["revocacao"] for c in CLASSES}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--visual", choices=VISUAIS, default="e3")
    ap.add_argument("--prompt", choices=llm.PROMPTS, default="P1_direto")
    ap.add_argument("--desempenho", action="store_true",
                    help="inclui recall por classe dos agentes na validacao")
    ap.add_argument("--divisao", choices=["validacao", "teste"], default="validacao")
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--sem-gramatica", action="store_true")
    ap.add_argument("--llm", choices=llm.MODELOS_LLM, default="llama31_8b")
    ap.add_argument("--pausa", type=float, default=0.5,
                    help="pausa (s) entre requisicoes para reduzir aquecimento")
    ap.add_argument("--fewshot", action="store_true",
                    help="etapa C: 6 exemplos fixos do treino (resultados/fewshot/exemplos_<visual>.json)")
    ap.add_argument("--clinico", choices=CLINICOS, default="rf",
                    help="agente clinico cujas probabilidades entram no texto (sensibilidade E1c)")
    args = ap.parse_args()
    clinico, suf_clin = CLINICOS[args.clinico]

    nome_vis, desc_vis = VISUAIS[args.visual]
    prefixo = "e5_llm_" if args.llm == "llama31_8b" else f"e5_{args.llm}_"  # nomes antigos preservados
    tag = f"{prefixo}{args.prompt}{'_conf' if args.desempenho else ''}_{args.visual}" \
          f"{'_semgram' if args.sem_gramatica else ''}{'_fs6' if args.fewshot else ''}{suf_clin}"
    exemplos = None
    if args.fewshot:
        arq_ex = DIR_RESULTADOS / "fewshot" / f"exemplos_{args.visual}.json"
        exemplos = [{"texto": "\n" + e["texto"], "diagnostico": e["diagnostico"]}
                    for e in json.loads(arq_ex.read_text(encoding="utf-8"))["exemplos"]]
    if args.limite:
        tag += f"_lim{args.limite}"
    dir_bruto = DIR_RESULTADOS / "llm_brutos"
    dir_bruto.mkdir(parents=True, exist_ok=True)
    arq_bruto = dir_bruto / f"{tag}_{args.divisao}.jsonl"

    df = carregar_divisao(args.divisao)
    pc = pd.read_csv(DIR_PREDICOES / f"{clinico}_{args.divisao}.csv")
    pv = pd.read_csv(DIR_PREDICOES / f"{nome_vis}_{args.divisao}.csv")
    casos = montar_casos(df, pc, pv, desc_vis)
    if args.limite:
        casos = casos.head(args.limite)

    bloco_conf = ""
    if args.desempenho:
        bloco_conf = llm.texto_desempenho({"Clinical agent": recall_validacao(clinico),
                                           "Image agent": recall_validacao(nome_vis)})
    prompt_sis = llm.PROMPTS[args.prompt]
    salvar_json({"prompt_sistema": prompt_sis, "bloco_desempenho": bloco_conf,
                 "esquema_json": llm.esquema(args.prompt), "formato_texto": VERSAO_FORMATO,
                 "exemplo_entrada": bloco_conf + "\n" + casos["texto"].iloc[0],
                 "fewshot": exemplos},
                DIR_RESULTADOS / "llm_brutos" / f"{tag}_prompt.json")

    # Retomada: respostas do modelo (validas ou invalidas) nunca sao refeitas;
    # apenas falhas de infraestrutura (servidor inacessivel) sao reprocessadas.
    feitos, n_refeitas = {}, 0
    if arq_bruto.exists():
        linhas = arq_bruto.read_text(encoding="utf-8").splitlines()
        manter = []
        for linha in linhas:
            r = json.loads(linha)
            if str(r.get("erro") or "").startswith("falha_requisicao"):
                n_refeitas += 1
                with open(dir_bruto / "falhas_infraestrutura.log", "a", encoding="utf-8") as fl:
                    fl.write(f"{tag}_{args.divisao}\t{linha}\n")
                continue
            feitos[r["img_id"]] = r
            manter.append(linha)
        if n_refeitas:
            arq_bruto.write_text("".join(l + "\n" for l in manter), encoding="utf-8")
            print(f"{n_refeitas} falhas de infraestrutura serao reprocessadas (ver falhas_infraestrutura.log)")
    pendentes = casos[~casos["img_id"].isin(feitos)]
    print(f"{tag} [{args.divisao}]: {len(casos)} casos, {len(pendentes)} pendentes")

    info_exec = {}
    if len(pendentes):
        mem0 = memoria_gpu_mib()
        with llm.ServidorLlama(log=dir_bruto / "llama_server.log", modelo=llm.MODELOS_LLM[args.llm]) as srv:
            mem1 = memoria_gpu_mib()
            info_exec = {"tempo_carga_modelo_s": srv.t_carga, "memoria_gpu_antes_mib": mem0,
                         "memoria_gpu_com_llm_mib": mem1,
                         "memoria_gpu_llm_mib": (mem1 - mem0) if mem0 and mem1 else None}
            print(f"Servidor pronto em {srv.t_carga:.0f}s; VRAM do LLM ~ {info_exec['memoria_gpu_llm_mib']} MiB")
            guarda = GuardaTermica(pausa_fixa=args.pausa)
            falhas_seguidas = 0
            with open(arq_bruto, "a", encoding="utf-8") as fh:
                for i, (_, c) in enumerate(pendentes.iterrows(), 1):
                    guarda.verificar()
                    if srv.proc.poll() is not None:
                        raise RuntimeError("llama-server encerrou; execute novamente para retomar")
                    reg = {"img_id": c["img_id"]}
                    try:
                        resp = llm.consultar(prompt_sis, bloco_conf + "\n" + c["texto"], args.prompt,
                                             gramatica=not args.sem_gramatica, exemplos=exemplos)
                        reg.update(resp)
                        d, conf, just, erro = llm.validar(resp["conteudo"])
                    except Exception as e:
                        d, conf, just, erro = None, None, None, f"falha_requisicao: {e}"
                    reg.update({"diagnostico": d, "confianca": conf, "justificativa": just, "erro": erro})
                    fh.write(json.dumps(reg, ensure_ascii=False) + "\n")
                    fh.flush()
                    feitos[c["img_id"]] = reg
                    falhas_seguidas = falhas_seguidas + 1 if str(erro or "").startswith("falha_requisicao") else 0
                    if falhas_seguidas >= 3:
                        raise RuntimeError("3 falhas de requisicao seguidas; interrompendo (retomavel)")
                    if i % 25 == 0 or i == len(pendentes):
                        print(f"  {i}/{len(pendentes)} lat={reg.get('latencia_s', 0):.2f}s "
                              f"GPU={temperatura()}C", flush=True)
            info_exec["termico"] = guarda.resumo()
    info_exec["falhas_infraestrutura_reprocessadas"] = n_refeitas

    regs = pd.DataFrame([feitos[i] for i in casos["img_id"]])
    base = df.set_index("img_id").loc[casos["img_id"]]
    pred = pd.DataFrame({"img_id": casos["img_id"].values, "patient_id": base["patient_id"].values,
                         "lesao_id": base["lesao_id"].values, "y_true": base["diagnostic"].values,
                         "pred": regs["diagnostico"].fillna("INVALIDA").values,
                         "confianca": regs["confianca"].values, "erro": regs["erro"].values,
                         "justificativa": regs["justificativa"].values})
    pred.to_csv(DIR_PREDICOES / f"{tag}_{args.divisao}.csv", index=False)

    n_inv = int((pred["pred"] == "INVALIDA").sum())
    lat = regs["latencia_s"].dropna()
    resumo = {
        "experimento": "E5", "tag": tag, "divisao": args.divisao, "visual": nome_vis,
        "prompt": args.prompt, "inclui_desempenho_validacao": args.desempenho,
        "gramatica_json": not args.sem_gramatica, "modelo": llm.MODELOS_LLM[args.llm].name, "llm": args.llm,
        "n_casos": len(pred), "n_invalidas": n_inv, "taxa_invalidas": n_inv / len(pred),
        "erros": pred["erro"].dropna().value_counts().to_dict(),
        "latencia_media_s": float(lat.mean()) if len(lat) else None,
        "latencia_mediana_s": float(lat.median()) if len(lat) else None,
        "tokens_prompt_medio": float(regs["tokens_prompt"].mean()) if "tokens_prompt" in regs else None,
        "tokens_saida_medio": float(regs["tokens_saida"].mean()) if "tokens_saida" in regs else None,
        "execucao": info_exec, "ambiente": info_ambiente(),
    }
    if args.divisao == "validacao":
        resumo["metricas_validacao"] = metricas_de_predicoes(pred, com_probs=False)
        print("VAL imagem:", resumo_linha(resumo["metricas_validacao"]["imagem"]))
    salvar_json(resumo, DIR_METRICAS / f"{tag}_{args.divisao}.json")
    print(f"Invalidas: {n_inv}; latencia media {resumo['latencia_media_s']}")
    print("Distribuicao das predicoes:", pred["pred"].value_counts().to_dict())


if __name__ == "__main__":
    main()
