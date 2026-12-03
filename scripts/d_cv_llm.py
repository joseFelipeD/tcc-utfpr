"""Etapa D (2/3): LLM integradora na validacao cruzada (zero-shot, P1_direto fixo).

Execucao: .venv\\Scripts\\python scripts\\d_cv_llm.py --fold 0 --llm gemma2_9b --visual convnext
Usa as predicoes FORA DA AMOSTRA dos agentes da propria particao (resultados/cv/f<k>_*_externa.csv),
o mesmo formato textual v1 e o mesmo prompt/esquema do E5. Retomavel; protecao termica.
Saida: resultados/cv/f<k>_llm_<llm>_<visual>_externa.csv (+ .jsonl bruto)
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentes import llm_integradora as llm  # noqa: E402
from agentes.comum import DIR_RESULTADOS, carregar_divisao  # noqa: E402
from agentes.estruturacao_textual import montar_casos  # noqa: E402
from agentes.termico import GuardaTermica, temperatura  # noqa: E402

DIR_CV = DIR_RESULTADOS / "cv"
DESC = {"effnet": "EfficientNet-B0, fine-tuned", "convnext": "ConvNeXt-Tiny, fine-tuned"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--llm", choices=llm.MODELOS_LLM, required=True)
    ap.add_argument("--visual", choices=DESC, required=True)
    ap.add_argument("--pausa", type=float, default=0.5)
    a = ap.parse_args()
    base = pd.concat([carregar_divisao(n) for n in ("treino", "validacao", "teste")], ignore_index=True).set_index("img_id")
    pc = pd.read_csv(DIR_CV / f"f{a.fold}_clinico_externa.csv")
    pv = pd.read_csv(DIR_CV / f"f{a.fold}_{a.visual}_externa.csv")
    ext = base.loc[pc["img_id"]].reset_index()
    casos = montar_casos(ext, pc, pv, DESC[a.visual])
    tag = f"f{a.fold}_llm_{a.llm}_{a.visual}"
    arq = DIR_CV / f"{tag}_externa.jsonl"
    feitos = {}
    if arq.exists():
        for l in arq.read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if not str(r.get("erro") or "").startswith("falha_requisicao"):
                feitos[r["img_id"]] = r
        arq.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in feitos.values()), encoding="utf-8")
    pend = casos[~casos["img_id"].isin(feitos)]
    print(f"{tag}: {len(casos)} casos, {len(pend)} pendentes", flush=True)
    prompt = llm.PROMPTS["P1_direto"]
    if len(pend):
        with llm.ServidorLlama(log=DIR_CV / "llama_server_cv.log", modelo=llm.MODELOS_LLM[a.llm]) as srv:
            guarda, seguidas = GuardaTermica(pausa_fixa=a.pausa), 0
            with open(arq, "a", encoding="utf-8") as fh:
                for i, (_, c) in enumerate(pend.iterrows(), 1):
                    guarda.verificar()
                    if srv.proc.poll() is not None:
                        raise RuntimeError("llama-server encerrou; execute novamente para retomar")
                    reg = {"img_id": c["img_id"]}
                    try:
                        resp = llm.consultar(prompt, "\n" + c["texto"], "P1_direto")
                        reg.update(resp)
                        d, conf, just, erro = llm.validar(resp["conteudo"])
                    except Exception as e:
                        d, conf, just, erro = None, None, None, f"falha_requisicao: {e}"
                    reg.update({"diagnostico": d, "confianca": conf, "justificativa": just, "erro": erro})
                    fh.write(json.dumps(reg, ensure_ascii=False) + "\n"); fh.flush()
                    feitos[c["img_id"]] = reg
                    seguidas = seguidas + 1 if str(erro or "").startswith("falha_requisicao") else 0
                    if seguidas >= 3:
                        raise RuntimeError("3 falhas seguidas; interrompendo (retomavel)")
                    if i % 50 == 0 or i == len(pend):
                        print(f"  {i}/{len(pend)} lat={reg.get('latencia_s', 0):.2f}s GPU={temperatura()}C", flush=True)
    regs = pd.DataFrame([feitos[i] for i in casos["img_id"]])
    out = pc[["img_id", "patient_id", "lesao_id", "y_true"]].copy()
    out["pred"] = regs["diagnostico"].fillna("INVALIDA").values
    out["erro"] = regs["erro"].values
    out["latencia_s"] = regs.get("latencia_s")
    out.to_csv(DIR_CV / f"{tag}_externa.csv", index=False)
    print(f"{tag}: invalidas {int((out['pred'] == 'INVALIDA').sum())}")


if __name__ == "__main__":
    main()
