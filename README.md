# Aprendizagem de máquina multimodal leve para apoio ao diagnóstico clínico

Código, resultados e artigo do Trabalho de Conclusão de Curso 2 de José Felipe Duarte Antunes Colman (Engenharia de Computação, UTFPR Campus Apucarana). Orientador: Prof. Dr. Daniel Prado de Campos. Coorientador: Prof. Dr. Wagner Endo.

O trabalho avalia uma arquitetura multimodal leve na base pública PAD-UFES-20 (seis classes de lesões de pele). Um agente clínico (Random Forest) e um agente visual (rede com ajuste fino) geram probabilidades, que são convertidas em texto estruturado e integradas por uma LLM local de 3 a 9 bilhões de parâmetros, sem ajuste fino e com saída JSON validada. A arquitetura é comparada com os agentes isolados, com a fusão simples das probabilidades, com uma fusão intermediária e com um modelo de visão e linguagem genérico, tudo executado em uma GPU de 8 GB.

O artigo está em [`artigo/artigo.pdf`](artigo/artigo.pdf).

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `agentes/` | agentes clínico e visual, estruturação textual, LLM integradora e utilitários |
| `scripts/` | um script por experimento (E1 a E8) e pelas análises complementares |
| `resultados/predicoes/` | predições por imagem de cada experimento (validação e teste) |
| `resultados/llm_brutos/` | respostas brutas das LLMs (`.jsonl`) e prompts usados |
| `resultados/cv/` | predições da validação cruzada por paciente e divisão de cada imagem (`folds.csv`) |
| `resultados/metricas/`, `resultados/tabelas/`, `resultados/figuras/` | métricas, tabelas e figuras geradas pelos scripts |
| `resultados/logs/` | saída de console de cada execução |
| `documentacao/` | metodologia, resultados detalhados e ambiente computacional (`ambiente.txt`) |
| `artigo/` | fonte LaTeX do artigo (modelo COENC-AP), figuras e scripts de conferência dos números |

Não estão no repositório: as imagens e os metadados da PAD-UFES-20, os modelos treinados (`.pt`, `.joblib`), os pesos das LLMs (`.gguf`) e os binários do llama.cpp, por tamanho ou por terem distribuição própria.

## Como reproduzir

Ambiente usado: Windows 11, Python 3.11.3, GPU NVIDIA RTX 3060 Ti (8 GB) e llama.cpp b12566 (CUDA 12.4). Versões completas em [`documentacao/ambiente.txt`](documentacao/ambiente.txt).

1. Crie o ambiente e instale as dependências:

   ```
   py -3.11 -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```

2. Baixe a PAD-UFES-20 em <https://data.mendeley.com/datasets/zr7vgbcyr2> e extraia em `dados/pad_ufes_20/` (`metadata.csv` e pasta `images/`).

3. Gere os metadados validados e a divisão por paciente (determinística, semente 42):

   ```
   .venv\Scripts\python scripts\analise_inicial.py
   .venv\Scripts\python scripts\dividir_dados_pad_ufes20.py
   ```

   A divisão de cada imagem pode ser conferida em `resultados/cv/folds.csv` (coluna `divisao_original`).

4. Baixe o llama.cpp b12566 (CUDA 12.4) em `ferramentas/llama.cpp-b12566/` e os GGUF Q4_K_M (repositórios de bartowski no Hugging Face) em `modelos/llm/`: Llama 3.1 8B Instruct, Llama 3.2 3B Instruct, Qwen2.5 7B Instruct, Gemma 2 9B it e Qwen2.5-VL-7B Instruct (com o `mmproj`). Os SHA-256 estão em `documentacao/ambiente.txt`.

5. Execute os experimentos na ordem descrita em [`documentacao/metodologia_experimentos.md`](documentacao/metodologia_experimentos.md) (seção 1). Os scripts com LLM iniciam e encerram o `llama-server` sozinhos e podem ser retomados após uma interrupção.

Os números do artigo podem ser conferidos contra as predições salvas, sem GPU:

```
.venv\Scripts\python -I artigo\conferencia\contar_consultas.py resultados
.venv\Scripts\python -I artigo\conferencia\conferir_metricas.py resultados
```

## Dados

A PAD-UFES-20 é de Pacheco et al. (2020), *Data in Brief*, v. 32, 106221, DOI [10.1016/j.dib.2020.106221](https://doi.org/10.1016/j.dib.2020.106221). Consulte a licença e as condições de uso na página da base antes de usá-la.

## Licença

Código sob a licença MIT (ver [`LICENSE`](LICENSE)).
