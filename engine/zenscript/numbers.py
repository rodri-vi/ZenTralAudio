"""Cifras → palabras (es, ca, en) para que la alineación fonética pueda situarlas.

La transcripción escribe «3» o «300.000», pero el alineador solo conoce letras.
Cubre enteros hasta 999 999 999; lo que no reconoce se deja tal cual (la
palabra quedará sin alinear y conservará los tiempos de la transcripción).
"""

from __future__ import annotations

import re

_ES_U = ["cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve", "diez", "once",
         "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete", "dieciocho", "diecinueve", "veinte",
         "veintiuno", "veintidós", "veintitrés", "veinticuatro", "veinticinco", "veintiséis", "veintisiete",
         "veintiocho", "veintinueve"]
_ES_T = ["", "", "", "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa"]
_ES_H = ["", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos", "seiscientos", "setecientos",
         "ochocientos", "novecientos"]

_CA_U = ["zero", "u", "dos", "tres", "quatre", "cinc", "sis", "set", "vuit", "nou", "deu", "onze", "dotze",
         "tretze", "catorze", "quinze", "setze", "disset", "divuit", "dinou"]
_CA_T = ["", "", "vint", "trenta", "quaranta", "cinquanta", "seixanta", "setanta", "vuitanta", "noranta"]

_EN_U = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_EN_T = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def _es(n: int) -> str:
    if n < 30:
        return _ES_U[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _ES_T[t] + (f" y {_ES_U[u]}" if u else "")
    if n == 100:
        return "cien"
    if n < 1000:
        h, r = divmod(n, 100)
        return _ES_H[h] + (f" {_es(r)}" if r else "")
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        head = "mil" if k == 1 else f"{_es(k)} mil"
        return head + (f" {_es(r)}" if r else "")
    m, r = divmod(n, 1_000_000)
    head = "un millón" if m == 1 else f"{_es(m)} millones"
    return head + (f" {_es(r)}" if r else "")


def _ca(n: int) -> str:
    if n < 20:
        return _CA_U[n]
    if n < 100:
        t, u = divmod(n, 10)
        if not u:
            return _CA_T[t]
        return f"{_CA_T[t]}-i-{_CA_U[u]}" if t == 2 else f"{_CA_T[t]}-{_CA_U[u]}"
    if n < 1000:
        h, r = divmod(n, 100)
        head = "cent" if h == 1 else f"{_CA_U[h]}-cents"
        return head + (f" {_ca(r)}" if r else "")
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        head = "mil" if k == 1 else f"{_ca(k)} mil"
        return head + (f" {_ca(r)}" if r else "")
    m, r = divmod(n, 1_000_000)
    head = "un milió" if m == 1 else f"{_ca(m)} milions"
    return head + (f" {_ca(r)}" if r else "")


def _en(n: int) -> str:
    if n < 20:
        return _EN_U[n]
    if n < 100:
        t, u = divmod(n, 10)
        return _EN_T[t] + (f"-{_EN_U[u]}" if u else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_EN_U[h]} hundred" + (f" {_en(r)}" if r else "")
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        return f"{_en(k)} thousand" + (f" {_en(r)}" if r else "")
    m, r = divmod(n, 1_000_000)
    return f"{_en(m)} million" + (f" {_en(r)}" if r else "")


_SPELL = {"es": _es, "ca": _ca, "en": _en}
_THOUSAND = {"es": "mil", "ca": "mil", "en": "thousand"}


def spell_for_alignment(text: str, language: str | None) -> str:
    """Texto pronunciable de una palabra de la transcripción."""
    fn = _SPELL.get(language or "")
    core = text.strip()
    if fn is None or not re.search(r"\d", core):
        return text
    stripped = core.strip("¿¡?!.,;:\"'()«»")
    if re.fullmatch(r"[.,]?0{3}", core.strip("?!;:")):  # «300» «.000» → «trescientos» «mil»
        return _THOUSAND[language]  # type: ignore[index]
    digits = stripped.replace(".", "").replace(",", "") if re.fullmatch(r"\d{1,3}([.,]\d{3})+", stripped) else stripped
    if digits.isdigit() and len(digits) <= 9:
        return fn(int(digits)).replace("-", " ")
    return text
