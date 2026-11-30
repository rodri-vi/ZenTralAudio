"""Dónde cortar entre dos palabras que se dicen seguidas, oyendo cada posible corte.

El alineador da el pico de cada letra, que llega tarde: el sonido de la palabra siguiente ya ha
empezado unos 60 ms antes. Aquí se prueba a cortar en varios puntos, se «oye» lo que queda con
el modelo fonético y se elige el tramo en que se entienden enteras las palabras propias y no
asoma ninguna letra de la vecina. Se ejecuta dentro del worker; la elección es NumPy puro.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

SR = 16000
STEP_S = 0.02
TAIL_LETTERS = 5  # letras junto al corte que se comparan (lo lejano no depende de él)
PAD_S = 0.2


def letters(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def edge_distance(expected: str, heard: str, side: str) -> int:
    """Letras distintas junto al corte; lo que haya más lejos no cuenta."""
    a, b = letters(expected), letters(heard)
    if side == "start":
        a, b = a[::-1], b[::-1]
    a = a[-TAIL_LETTERS:]
    row = [0] * (len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def inside_distance(expected: str, heard: str, side: str) -> int:
    """Lo mismo dentro de una frase más larga: cuánto falla el modelo aunque no haya corte."""
    a, b = letters(expected), letters(heard)
    a = a[-TAIL_LETTERS:] if side == "end" else a[:TAIL_LETTERS]
    row = [0] * (len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return min(row)


def choose(costs: list[int], *, keep: float, prefer: int) -> int:
    """Índice elegido: dentro del tramo más largo con el menor coste (a igualdad, el que roza ``prefer``).

    ``keep`` (0–1): en qué punto del tramo; 0 es el extremo anterior en el tiempo.
    """
    best = min(costs)
    runs: list[tuple[int, int]] = []
    for i, c in enumerate(costs):
        if c != best:
            continue
        if runs and runs[-1][1] == i - 1:
            runs[-1] = (runs[-1][0], i)
        else:
            runs.append((i, i))
    a, b = max(runs, key=lambda r: (r[1] - r[0], -min(abs(r[0] - prefer), abs(r[1] - prefer))))
    return int(round(a + keep * (b - a)))


def search(items: list[dict[str, Any]], read: Callable[[str], np.ndarray],
           hear: Callable[[list[np.ndarray]], list[str]]) -> list[dict[str, Any]]:
    """Cada elemento: ``input``, ``side`` ("end"/"start"), ``words``, ``center`` (s), ``lo`` y ``hi`` (s)."""
    out = []
    pad = np.zeros(int(PAD_S * SR), dtype=np.float32)
    for item in items:
        x = read(item["input"])
        side, center = item["side"], float(item["center"])
        n = int(round((float(item["hi"]) - float(item["lo"])) / STEP_S)) + 1
        offsets = [float(item["lo"]) + k * STEP_S for k in range(n)]
        clips, kept = [], []
        for off in offsets:
            at = int((center + off) * SR)
            part = x[:at] if side == "end" else x[max(0, at) :]
            if part.shape[0] < int(0.15 * SR):
                continue
            clips.append(np.concatenate([part, pad]) if side == "end" else np.concatenate([pad, part]))
            kept.append(off)
        text = " ".join(item["words"])
        if not clips or not letters(text):
            out.append({"offset": 0.0, "cost": 0, "base": 0, "heard": "", "lo": 0.0, "hi": 0.0, "before": 0})
            continue
        heard = hear([*clips, x])
        costs = [edge_distance(text, h, side) for h in heard[:-1]]
        prefer = int(np.argmin([abs(o) for o in kept]))
        k = choose(costs, keep=0.5, prefer=prefer)
        same = [i for i, c in enumerate(costs) if c == costs[k]]
        lo = hi = k
        while lo - 1 in same:
            lo -= 1
        while hi + 1 in same:
            hi += 1
        out.append({"offset": round(kept[k], 4), "cost": int(costs[k]), "base": inside_distance(text, heard[-1], side),
                    "heard": heard[k], "lo": round(kept[lo], 4), "hi": round(kept[hi], 4), "before": int(costs[prefer])})
    return out


# --------------------------------------------------------------------------- uniones


def blend(a: np.ndarray, b: np.ndarray, fade: int) -> np.ndarray:
    """``a`` seguido de ``b`` con un fundido de igual potencia de ``fade`` muestras."""
    fade = min(fade, a.shape[0], b.shape[0])
    if fade < 2:
        return np.concatenate([a, b])
    t = np.linspace(0, np.pi / 2, fade, dtype=np.float32)
    mid = a[-fade:] * np.cos(t) + b[:fade] * np.sin(t)
    return np.concatenate([a[:-fade], mid, b[fade:]]).astype(np.float32)


def pick_join(costs: np.ndarray, left: list[float], right: list[float], prior: tuple[float, float]) -> tuple[int, int]:
    """La unión que mejor se entiende y, entre las iguales, la que tiene vecinas igual de buenas.

    Un acierto aislado en la rejilla suele ser casualidad del modelo: cada opción se valora
    también por las de alrededor. A igualdad, la más cercana a ``prior`` (la habitual).
    """
    pad = np.pad(costs.astype(float), 1, mode="edge")
    near = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) / 4
    dist = np.abs(np.array(left)[:, None] - prior[0]) + np.abs(np.array(right)[None, :] - prior[1])
    score = costs + 0.35 * near + 2.0 * dist
    return tuple(int(v) for v in np.unravel_index(int(np.argmin(score)), score.shape))  # type: ignore[return-value]


def search_joins(items: list[dict[str, Any]], read: Callable[[str], np.ndarray],
                 hear: Callable[[list[np.ndarray]], list[str]]) -> list[dict[str, Any]]:
    """Cada elemento: ``a`` y ``b`` (audios), ``at_a`` y ``at_b`` (s: límite en cada uno), ``off_a`` y ``off_b``
    (desplazamientos que probar), ``words_a`` y ``words_b``, ``fade`` (s)."""
    out = []
    for item in items:
        a, b = read(item["a"]), read(item["b"])
        fade = int(float(item["fade"]) * SR)
        la, lb = letters(" ".join(item["words_a"])), letters(" ".join(item["words_b"]))
        expected = la[-TAIL_LETTERS:] + lb[:TAIL_LETTERS]
        clips = []
        for x in item["off_a"]:
            end = int((float(item["at_a"]) + x) * SR) + fade // 2
            for y in item["off_b"]:
                start = max(0, int((float(item["at_b"]) + y) * SR) - fade // 2)
                clips.append(blend(a[: max(1, end)], b[start:], fade))
        heard = hear([*clips, a, b])
        costs = np.array([substring_distance(expected, h) for h in heard[: len(clips)]])
        grid = costs.reshape(len(item["off_a"]), len(item["off_b"]))
        i, j = pick_join(grid, item["off_a"], item["off_b"], tuple(item["prior"]))
        base = inside_distance(la, heard[-2], "end") + inside_distance(lb, heard[-1], "start")
        out.append({"off_a": item["off_a"][i], "off_b": item["off_b"][j], "cost": int(grid[i, j]), "base": int(base),
                    "best": int(grid.min()), "heard": heard[i * len(item["off_b"]) + j]})
    return out


def substring_distance(expected: str, heard: str) -> int:
    """Letras distintas entre ``expected`` y el trozo de ``heard`` que más se le parece."""
    a, b = letters(expected), letters(heard)
    row = [0] * (len(b) + 1)
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return min(row)
