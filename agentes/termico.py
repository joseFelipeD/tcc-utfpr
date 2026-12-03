"""Protecao termica da GPU (adicionada apos um desligamento por superaquecimento).

Antes de cada lote/requisicao, consulta a temperatura via NVML. Se atingir
LIMITE_C, pausa ate cair para RETOMA_C. Nao altera nenhuma configuracao do
sistema (clock/potencia); apenas reduz o ciclo de trabalho.
"""
from __future__ import annotations

import time

LIMITE_C = 72
RETOMA_C = 62

_h = None


def _handle():
    global _h
    if _h is None:
        import pynvml
        pynvml.nvmlInit()
        _h = pynvml.nvmlDeviceGetHandleByIndex(0)
    return _h


def temperatura() -> int | None:
    try:
        import pynvml
        return pynvml.nvmlDeviceGetTemperature(_handle(), pynvml.NVML_TEMPERATURE_GPU)
    except Exception:
        return None


class GuardaTermica:
    def __init__(self, limite: int = LIMITE_C, retoma: int = RETOMA_C, pausa_fixa: float = 0.0):
        self.limite, self.retoma, self.pausa_fixa = limite, retoma, pausa_fixa
        self.n_pausas, self.tempo_pausado, self.t_max = 0, 0.0, 0

    def verificar(self) -> None:
        if self.pausa_fixa:
            time.sleep(self.pausa_fixa)
        t = temperatura()
        if t is None:
            return
        self.t_max = max(self.t_max, t)
        if t >= self.limite:
            t0 = time.time()
            print(f"  [termico] GPU {t} C >= {self.limite} C; pausando ate {self.retoma} C", flush=True)
            while (t := temperatura()) is not None and t > self.retoma:
                time.sleep(5)
            self.n_pausas += 1
            self.tempo_pausado += time.time() - t0
            print(f"  [termico] retomando ({t} C, pausa {time.time() - t0:.0f}s)", flush=True)

    def resumo(self) -> dict:
        return {"temp_max_gpu_c": self.t_max, "n_pausas_termicas": self.n_pausas,
                "tempo_pausado_s": round(self.tempo_pausado, 1),
                "limite_c": self.limite, "retoma_c": self.retoma, "pausa_fixa_s": self.pausa_fixa}
