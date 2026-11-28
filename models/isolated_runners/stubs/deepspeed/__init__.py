"""Sustituto mínimo de DeepSpeed para la inferencia de resemble-enhance.

resemble-enhance importa DeepSpeed en módulos que solo se usan para entrenar.
DeepSpeed no tiene soporte para macOS; este paquete satisface esas importaciones
y falla de forma explícita si alguien intenta entrenar. El worker IA lo añade a
``sys.path`` únicamente cuando el DeepSpeed real no está instalado.
"""


class _Unavailable:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("DeepSpeed no está disponible: solo se admite inferencia.")


DeepSpeedConfig = _Unavailable
DeepSpeedEngine = _Unavailable


def initialize(*args, **kwargs):
    raise RuntimeError("DeepSpeed no está disponible: solo se admite inferencia.")


def init_distributed(*args, **kwargs):
    return None
