"""Pintado a prueba de fallos.

Si ``paintEvent`` lanza una excepción, su ``QPainter`` puede quedarse abierto (lo retiene la
traza) y Qt se cierra de golpe al volcar la ventana, porque la imagen sigue «en uso». Aquí el
fallo se registra una vez, se suelta la traza y el resto de la interfaz sigue funcionando.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from functools import wraps
from typing import Any

logger = logging.getLogger("zentralaudio.paint")
_REPORTED: set[str] = set()


def safe_paint(paint: Callable[..., None]) -> Callable[..., None]:
    @wraps(paint)
    def wrapper(self: Any, event: Any) -> None:
        try:
            paint(self, event)
        except Exception as exc:
            name = f"{type(self).__name__}:{type(exc).__name__}"
            if name not in _REPORTED:  # se repinta muchas veces por segundo: un aviso basta
                _REPORTED.add(name)
                logger.exception("No se pudo pintar %s", type(self).__name__)
            # La traza guarda las variables locales de ``paint`` (el QPainter entre ellas).
            exc.__traceback__ = None

    return wrapper
