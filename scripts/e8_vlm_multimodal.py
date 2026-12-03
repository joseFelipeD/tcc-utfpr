"""E8 - Referencia multimodal "pesada": modelo de visao e linguagem (VLM) zero-shot.

Execucao (raiz do TCC):
    .venv\\Scripts\\python scripts\\e8_vlm_multimodal.py --divisao validacao [--limite 5]
    .venv\\Scripts\\python scripts\\e8_vlm_multimodal.py --divisao teste

Um unico modelo grande (Qwen2.5-VL-7B-Instruct, GGUF Q4_K_M + projetor de visao f16, via
llama-server) recebe a FOTO da lesao e a MESMA ficha clinica textual usada no E5 (idade,
regiao, sintomas; formato v1), sem agentes especialistas e sem probabilidades, e responde
com uma das 6 classes em JSON (gramatica do llama.cpp). Sem fine-tuning; prompt fixo;
temperatura 0. Configuracao unica (nada e escolhido no teste).
Modelo descartado: MedGemma (e MedSigLIP, que compartilha o codificador visual). O relatorio tecnico
(arXiv 2507.05201, Sec. 2.1.1, Tabela 1) lista "PAD-UFES-20 | 2,047 | Vision, PT": a base foi usada
no aprimoramento do codificador visual e no pre-treino -> contaminacao do nosso teste.
Imagem: RGB, redimensionada para 448x448 (~256 tokens visuais no Qwen2.5-VL), PNG em base64.
Saidas: resultados/llm_brutos/e8_vlm_qwen25vl7b_<divisao>.jsonl, predicoes/ e metricas/.
"""
import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes import llm_integradora as llm  # noqa: E402
from agentes.comum import (  # noqa: E402
    DIR_METRICAS, DIR_PREDICOES, DIR_RESULTADOS, RAIZ, carregar_divisao, info_ambiente,
    metricas_de_predicoes, resumo_linha, salvar_json,
)
from agentes.estruturacao_textual import NOMES_EN, SINTOMAS, _SIMNAO  # noqa: E402
from agentes.termico import GuardaTermica, temperatura  # noqa: E402

MODELO = RAIZ / "modelos" / "llm" / "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"
MMPROJ = RAIZ / "modelos" / "llm" / "mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf"
TAM = 448
TAG = "e8_vlm_qwen25vl7b"
_LISTA = "\n".join(f"- {c}: {n}" for c, n in NOMES_EN.items())
PROMPT = (
    "You are a clinical decision-support system for skin lesions. You receive a photograph of one skin "
    "lesion and the clinical information from the patient record.\n\n"
    f"The lesion belongs to exactly one of these six diagnostic classes:\n{_LISTA}\n\n"
    "Analyse the photograph together with the clinical information and choose the single most likely "
    "diagnosis. Do not invent findings that are not in the input.\n\n"
    "Answer only with a JSON object with the keys \"diagnosis\" (one of ACK, BCC, MEL, NEV, SCC, SEK), "
    "\"confidence\" (a number between 0 and 1) and \"justification\" (one short sentence)."
)


def texto_clinico(r) -> str:
    """Mesmo bloco clinico do formato v1 (agentes/estruturacao_textual.py), sem os agentes."""
    regiao = str(r["region"]).lower().replace("_", " ")
    sint = "\n".join(f"- {rot}: {_SIMNAO.get(str(r[col]), 'unknown')}" for col, rot in SINTOMAS)
    return f"## Clinical information\n- Age: {int(r['age'])} years\n- Anatomical region: {regiao}\n{sint}\n"


def imagem_b64(caminho) -> str:
    with Image.open(caminho) as im:
        im = im.convert("RGB").resize((TAM, TAM), Image.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def consultar_vlm(texto, b64, timeout=180):
    corpo = {"messages": [{"role": "system", "content": PROMPT},
                          {"role": "user", "content": [
                              {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                              {"type": "text", "text": texto}]}],
             "temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": llm.SEMENTE_LLM, "max_tokens": 256,
             "response_format": {"type": "json_schema",
                                 "json_schema": {"name": "diagnostico", "schema": llm.esquema("P1_direto")}}}
    t0 = time.perf_counter()
    r = requests.post(f"{llm.URL}/v1/chat/completions", json=corpo, timeout=timeout)
    lat = time.perf_counter() - t0
    r.raise_for_status()
    j = r.json()
    return {"conteudo": j["choices"][0]["message"]["content"], "finish_reason": j["choices"][0].get("finish_reason"),
            "tokens_prompt": j.get("usage", {}).get("prompt_tokens"),
            "tokens_saida": j.get("usage", {}).get("completion_tokens"), "latencia_s": lat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--divisao", choices=["validacao", "teste"], default="validacao")
    ap.add_argument("--limite", type=int, default=None)
    ap.add_argument("--pausa", type=float, default=0.5)
    a = ap.parse_args()
    tag = TAG + (f"_lim{a.limite}" if a.limite else "")
    df = carregar_divisao(a.divisao)
    if a.limite:
        df = df.head(a.limite)
    dir_b = DIR_RESULTADOS / "llm_brutos"
    arq = dir_b / f"{tag}_{a.divisao}.jsonl"
    salvar_json({"prompt_sistema": PROMPT, "tamanho_imagem": TAM, "modelo": MODELO.name, "mmproj": MMPROJ.name,
                 "exemplo_texto": texto_clinico(df.iloc[0])}, dir_b / f"{TAG}_prompt.json")
    feitos = {}
    if arq.exists():
        manter = []
        for l in arq.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if str(r.get("erro") or "").startswith("falha_requisicao"):
                continue
            feitos[r["img_id"]] = r
            manter.append(l)
        arq.write_text("".join(x + "\n" for x in manter), encoding="utf-8")
    pend = df[~df["img_id"].isin(feitos)]
    print(f"{tag} [{a.divisao}]: {len(df)} casos, {len(pend)} pendentes", flush=True)
    info = {}
    if len(pend):
        with llm.ServidorLlama(log=dir_b / "llama_server_vlm.log", modelo=MODELO, mmproj=MMPROJ) as srv:
            info["tempo_carga_s"] = srv.t_carga
            guarda = GuardaTermica(pausa_fixa=a.pausa)
            seguidas = 0
            with open(arq, "a", encoding="utf-8") as fh:
                for i, (_, r) in enumerate(pend.iterrows(), 1):
                    guarda.verificar()
                    if srv.proc.poll() is not None:
                        raise RuntimeError("llama-server encerrou; execute novamente para retomar")
                    reg = {"img_id": r["img_id"]}
                    try:
                        resp = consultar_vlm(texto_clinico(r), imagem_b64(r["caminho_abs"]))
                        reg.update(resp)
                        d, conf, just, erro = llm.validar(resp["conteudo"])
                    except Exception as e:
                        d, conf, just, erro = None, None, None, f"falha_requisicao: {e}"
                    reg.update({"diagnostico": d, "confianca": conf, "justificativa": just, "erro": erro})
                    fh.write(json.dumps(reg, ensure_ascii=False) + "\n"); fh.flush()
                    feitos[r["img_id"]] = reg
                    seguidas = seguidas + 1 if str(erro or "").startswith("falha_requisicao") else 0
                    if seguidas >= 3:
                        raise RuntimeError("3 falhas seguidas; interrompendo (retomavel)")
                    if i % 25 == 0 or i == len(pend):
                        print(f"  {i}/{len(pend)} lat={reg.get('latencia_s', 0):.2f}s GPU={temperatura()}C", flush=True)
            info["termico"] = guarda.resumo()
    regs = pd.DataFrame([feitos[i] for i in df["img_id"]])
    pred = pd.DataFrame({"img_id": df["img_id"].values, "patient_id": df["patient_id"].values,
                         "lesao_id": df["lesao_id"].values, "y_true": df["diagnostic"].values,
                         "pred": regs["diagnostico"].fillna("INVALIDA").values, "confianca": regs["confianca"].values,
                         "erro": regs["erro"].values, "justificativa": regs["justificativa"].values})
    pred.to_csv(DIR_PREDICOES / f"{tag}_{a.divisao}.csv", index=False)
    n_inv = int((pred["pred"] == "INVALIDA").sum())
    res = {"experimento": "E8", "tag": tag, "divisao": a.divisao, "modelo": MODELO.name, "mmproj": MMPROJ.name,
           "n_casos": len(pred), "n_invalidas": n_inv, "erros": pred["erro"].dropna().value_counts().to_dict(),
           "latencia_media_s": float(regs["latencia_s"].mean()), "tokens_prompt_medio": float(regs["tokens_prompt"].mean()),
           "execucao": info, "ambiente": info_ambiente()}
    if a.divisao == "validacao":
        res["metricas_validacao"] = metricas_de_predicoes(pred, com_probs=False)
        print("VAL imagem:", resumo_linha(res["metricas_validacao"]["imagem"]))
    salvar_json(res, DIR_METRICAS / f"{tag}_{a.divisao}.json")
    print(f"Invalidas: {n_inv}; latencia media {res['latencia_media_s']:.2f}s; predicoes: {pred['pred'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
