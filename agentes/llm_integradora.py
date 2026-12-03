"""LLM integradora (Llama 3.1 8B Instruct, GGUF Q4_K_M, via llama.cpp/llama-server).

- Sem fine-tuning; prompt de sistema fixo (PROMPTS) e documentado.
- Geracao deterministica: temperature=0, top_k=1, seed fixa, 1 slot.
- Saida estruturada: JSON restrito por JSON Schema (gramatica do llama.cpp).
  Mesmo assim, toda resposta e validada; respostas invalidas sao registradas
  e contadas como erro (nunca substituidas pelo rotulo verdadeiro).
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import requests

from .comum import CLASSES, RAIZ
from .estruturacao_textual import NOMES_EN

DIR_LLAMA = RAIZ / "ferramentas" / "llama.cpp-b12566"
MODELO_GGUF = RAIZ / "modelos" / "llm" / "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf"
PORTA = 8081
URL = f"http://127.0.0.1:{PORTA}"
SEMENTE_LLM = 42

_LISTA = "\n".join(f"- {c}: {n}" for c, n in NOMES_EN.items())

_BASE = (
    "You are the integration module of a clinical decision-support system for skin lesions. "
    "For one lesion photograph you receive: (1) clinical information from the patient record and "
    "(2) the class probabilities produced by two specialist agents: a clinical agent (a Random Forest "
    "trained on clinical data only) and an image agent (a convolutional neural network trained on lesion "
    "photographs only).\n\n"
    f"The lesion belongs to exactly one of these six diagnostic classes:\n{_LISTA}\n\n"
    "Integrate all the evidence and choose the single most likely diagnosis. The agents may disagree "
    "and their probabilities may be miscalibrated; weigh them together with the clinical information. "
    "Do not invent findings that are not in the input.\n\n"
)

_SAIDA = {
    "direto": (
        "Answer only with a JSON object with the keys \"diagnosis\" (one of ACK, BCC, MEL, NEV, SCC, SEK), "
        "\"confidence\" (a number between 0 and 1) and \"justification\" (one short sentence)."
    ),
    "raciocinio": (
        "Answer only with a JSON object with the keys \"justification\" (at most two short sentences "
        "comparing the evidence), then \"diagnosis\" (one of ACK, BCC, MEL, NEV, SCC, SEK) and "
        "\"confidence\" (a number between 0 and 1)."
    ),
}

PROMPTS = {
    "P1_direto": _BASE + _SAIDA["direto"],
    "P2_raciocinio": _BASE + _SAIDA["raciocinio"],
}


# ---------------------------------------------------------------------------
# Variante inspirada no MoMA (Gao et al., 2025; repositorio Apache-2.0
# git.doit.wisc.edu/.../moma, arquivo aggregator_predictor_agents/aggregate/config.py).
# No MoMA: agentes especialistas -> texto; AGREGADOR (Llama-3.1-8B-Instruct,
# zero-shot) escreve um resumo unificado; PREDITOR (Llama-3.1-8B com LoRA,
# unico componente ajustado) classifica a partir do resumo.
# Aqui: o agregador segue a mesma estrutura de prompt (Role / Objective /
# Task Instructions / Compose a Unified Summary), adaptada a dermatologia;
# o preditor e zero-shot (sem fine-tuning, conforme o escopo do TCC).
# ---------------------------------------------------------------------------
PROMPT_AGREGADOR_MOMA = (
    "Role:\n"
    "You are a dermatologist working within a clinical decision-support system, responsible for "
    "assessing a skin lesion. Your evaluation will be based on the outputs of specialist agents, which "
    "include the patient's clinical information, the class probabilities of a clinical agent (trained on "
    "clinical data only) and the class probabilities of an image agent (trained on lesion photographs only).\n\n"
    f"The candidate diagnoses are:\n{_LISTA}\n\n"
    "Objective:\n"
    "Develop a focused summary of the evidence about this lesion. Avoid referencing the agents' "
    "internal methods and do not invent findings that are not in the input.\n\n"
    "Task Instructions:\n\n"
    "1. Assess the clinical evidence:\n"
    "    - Review age, anatomical region and symptoms (itching, growth, pain, change, bleeding, elevation) "
    "and note which candidate diagnoses they support or argue against.\n\n"
    "2. Summarize the specialist agent outputs:\n"
    "    - Report the most likely classes of each agent with their probabilities.\n\n"
    "3. Evaluate agreement and conflicts:\n"
    "    - State whether the agents agree. When they disagree, explain which evidence supports each "
    "alternative, considering that agent probabilities may be miscalibrated.\n\n"
    "4. Compose a unified summary:\n"
    "    - Write a concise summary integrating the clinical information and both agents, prioritizing "
    "the key findings. Do not state a final diagnosis.\n\n"
    "Output format:\n"
    "Carry out steps 1 to 3 internally. Output ONLY the unified summary of step 4, as a single "
    "paragraph of at most 150 words, without headings or lists."
)
# Versao do prompt do agregador: v1 (sem "Output format") gerava as 4 secoes por
# extenso e era truncado em 320 tokens no teste de 5 casos; v2 = versao atual.
VERSAO_AGREGADOR_MOMA = "v2"

PROMPT_PREDITOR_MOMA = (
    "You are the predictor agent of a clinical decision-support system for skin lesions. You receive a "
    "unified summary of the evidence about one lesion, written by an aggregator agent.\n\n"
    f"The lesion belongs to exactly one of these six diagnostic classes:\n{_LISTA}\n\n"
    "Choose the single most likely diagnosis. Answer only with a JSON object with the keys "
    "\"diagnosis\" (one of ACK, BCC, MEL, NEV, SCC, SEK), \"confidence\" (a number between 0 and 1) "
    "and \"justification\" (one short sentence)."
)


def esquema(variante: str) -> dict:
    props = {
        "diagnosis": {"type": "string", "enum": CLASSES},
        "confidence": {"type": "number"},
        "justification": {"type": "string", "maxLength": 300},
    }
    ordem = (["justification", "diagnosis", "confidence"] if "raciocinio" in variante
             else ["diagnosis", "confidence", "justification"])
    return {"type": "object", "properties": {k: props[k] for k in ordem}, "required": ordem,
            "additionalProperties": False}


def texto_desempenho(desempenho: dict | None) -> str:
    """Bloco opcional com o desempenho dos agentes NA VALIDACAO (recall por classe)."""
    if not desempenho:
        return ""
    linhas = ["## Reliability of each agent on a held-out validation set (recall per class)"]
    for nome, rec in desempenho.items():
        linhas.append(f"- {nome}: " + ", ".join(f"{c} {rec[c]:.2f}" for c in CLASSES))
    return "\n".join(linhas) + "\n"


def validar(conteudo: str) -> tuple[str | None, float | None, str | None, str | None]:
    """Retorna (classe, confianca, justificativa, erro)."""
    try:
        obj = json.loads(conteudo)
    except Exception as e:  # JSON malformado/truncado
        return None, None, None, f"json_invalido: {e}"
    if not isinstance(obj, dict):
        return None, None, None, "json_nao_objeto"
    d = str(obj.get("diagnosis", "")).strip().upper()
    if d not in CLASSES:
        return None, None, obj.get("justification"), f"classe_invalida: {obj.get('diagnosis')!r}"
    conf = obj.get("confidence")
    try:
        conf = float(conf)
    except Exception:
        conf = None
    return d, conf, obj.get("justification"), None


MODELOS_LLM = {
    "llama31_8b": MODELO_GGUF,
    "qwen25_7b": RAIZ / "modelos" / "llm" / "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    "llama32_3b": RAIZ / "modelos" / "llm" / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    # Gemma 2 9B: ~5,4 GB de pesos; contexto reduzido para caber nos 8 GB de VRAM
    # (os prompts tem ~550 tokens + <=256 de saida). O template de chat do Gemma nao
    # tem papel "system": o llama.cpp antepoe o prompt de sistema a 1a mensagem do usuario.
    "gemma2_9b": RAIZ / "modelos" / "llm" / "gemma-2-9b-it-Q4_K_M.gguf",
}
CTX_POR_MODELO = {"gemma-2-9b-it-Q4_K_M.gguf": 2048}


class ServidorLlama:
    def __init__(self, ctx: int | None = None, log: Path | None = None, modelo: Path = MODELO_GGUF,
                 mmproj: Path | None = None):
        ctx = ctx or CTX_POR_MODELO.get(Path(modelo).name, 4096)
        self.ctx, self.log, self.proc, self.modelo, self.mmproj = ctx, log, None, modelo, mmproj

    def __enter__(self):
        exe = DIR_LLAMA / "llama-server.exe"
        env = os.environ.copy()
        # DLLs CUDA 12 (cudart/cublas) fornecidas pelo PyTorch cu126 do .venv
        torch_lib = RAIZ / ".venv" / "Lib" / "site-packages" / "torch" / "lib"
        env["PATH"] = f"{DIR_LLAMA};{torch_lib};" + env["PATH"]
        cmd = [str(exe), "-m", str(self.modelo), "-ngl", "99", "-c", str(self.ctx), "-np", "1",
               "--host", "127.0.0.1", "--port", str(PORTA), "--seed", str(SEMENTE_LLM)]
        if self.mmproj:  # modelo de visao e linguagem (E8)
            cmd += ["--mmproj", str(self.mmproj)]
        fh = open(self.log, "w", encoding="utf-8") if self.log else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        t0 = time.time()
        while time.time() - t0 < 300:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server terminou (codigo {self.proc.returncode}); ver {self.log}")
            try:
                if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                    self.t_carga = time.time() - t0
                    return self
            except requests.RequestException:
                pass
            time.sleep(1)
        raise TimeoutError("llama-server nao respondeu")

    def __exit__(self, *a):
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def mensagens_fewshot(exemplos: list[dict], variante: str) -> list[dict]:
    """Converte exemplos (texto + diagnostico confirmado) em turnos usuario/assistente.
    A resposta do exemplo segue o mesmo esquema JSON exigido da LLM."""
    msgs = []
    for e in exemplos:
        resp = {"diagnosis": e["diagnostico"], "confidence": 0.9,
                "justification": "Reference case with confirmed diagnosis."}
        if "raciocinio" in variante:
            resp = {"justification": resp["justification"], "diagnosis": resp["diagnosis"], "confidence": 0.9}
        msgs += [{"role": "user", "content": e["texto"]},
                 {"role": "assistant", "content": json.dumps(resp)}]
    return msgs


def consultar(prompt_sistema: str, texto_caso: str, variante: str, gramatica: bool = True,
              max_tokens: int = 256, timeout: int = 120, exemplos: list[dict] | None = None) -> dict:
    """variante: nome do prompt (define a ordem das chaves do JSON). Com gramatica=False e
    variante="texto_livre", retorna texto livre (usado pelo agregador estilo MoMA).
    exemplos: few-shot fixo (etapa C), inserido como turnos antes do caso."""
    corpo = {
        "messages": [{"role": "system", "content": prompt_sistema}]
                    + (mensagens_fewshot(exemplos, variante) if exemplos else [])
                    + [{"role": "user", "content": texto_caso}],
        "temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": SEMENTE_LLM,
        "max_tokens": max_tokens, "cache_prompt": True,
    }
    if gramatica:
        corpo["response_format"] = {"type": "json_schema",
                                    "json_schema": {"name": "diagnostico", "schema": esquema(variante)}}
    t0 = time.perf_counter()
    r = requests.post(f"{URL}/v1/chat/completions", json=corpo, timeout=timeout)
    lat = time.perf_counter() - t0
    r.raise_for_status()
    j = r.json()
    return {"conteudo": j["choices"][0]["message"]["content"],
            "finish_reason": j["choices"][0].get("finish_reason"),
            "tokens_prompt": j.get("usage", {}).get("prompt_tokens"),
            "tokens_saida": j.get("usage", {}).get("completion_tokens"),
            "latencia_s": lat}
