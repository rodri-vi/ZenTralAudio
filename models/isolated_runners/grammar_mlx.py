"""Corrector gramatical en la GPU de Apple (MLX), sin conexión, para el runtime ``voice-mlx-python``.

Modelo: Qwen3.5-4B de 4 bits (Apache-2.0), 3 GB. Propone la frase corregida; cada cambio se mide por separado:
cuánto más natural es la frase con él que sin él, según el propio modelo. Los cambios innecesarios («qué pasa» →
«qué pasará») no mejoran nada y se descartan; los errores de verdad, mucho.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import grammar_rules as rules

NEED_MODEL = 0.25  # mejora mínima (log-probabilidad) de un cambio propuesto por el modelo
NEED_SWAP = 1.0  # si cambia una palabra pequeña por otra de distinta clase («en» → «a»)
NEED_RULE = 2.5  # y de una alternativa probada por sistema: hay muchas, así que se exige más
ROUNDS = 2

_SYSTEM = {
    "es": ("Eres corrector de español. Recibes una frase transcrita de una grabación hablada. Corrige SOLO los errores "
           "gramaticales: concordancia de género y número, tiempos y formas verbales, preposiciones, palabras repetidas o "
           "que faltan. No cambies palabras que ya son correctas, ni el estilo, ni el orden, ni el sentido; no quites "
           "muletillas ni acortes. Si la frase es correcta, devuélvela idéntica. Responde únicamente con la frase."),
    "ca": ("Ets corrector de català. Reps una frase transcrita d'una gravació parlada. Corregeix NOMÉS els errors "
           "gramaticals: concordança de gènere i nombre, temps i formes verbals, preposicions, paraules repetides o que "
           "falten. No canviïs paraules que ja són correctes, ni l'estil, ni l'ordre, ni el sentit; no escurcis. Si la "
           "frase és correcta, torna-la idèntica. Respon únicament amb la frase."),
    "en": ("You are an English proofreader. You receive a sentence transcribed from speech. Fix ONLY grammar errors: "
           "agreement, verb tenses and forms, prepositions, articles, repeated or missing words. Do not change words that "
           "are already correct, nor the style, order or meaning; do not shorten. If the sentence is correct, return it "
           "unchanged. Answer only with the sentence."),
}
_SHOTS = {
    "es": [("La casa blanco está al final del calle.", "La casa blanca está al final de la calle."),
           ("Pues nada, mañana seguimos con el trabajo.", "Pues nada, mañana seguimos con el trabajo."),
           ("Ellos quiere que le ayudamos con la mudanza.", "Ellos quieren que les ayudemos con la mudanza."),
           ("Cuando era niño, veraneaba en casa de mis tíos.", "Cuando era niño, veraneaba en casa de mis tíos."),
           ("Nos dijo lo que teníamos hacer.", "Nos dijo lo que teníamos que hacer."),
           ("El hacha y el arma estaban en el agua fría.", "El hacha y el arma estaban en el agua fría.")],
    "ca": [("La casa blanc és al final del carrer.", "La casa blanca és al final del carrer."),
           ("Doncs res, demà continuem amb la feina.", "Doncs res, demà continuem amb la feina."),
           ("Ells vol que els ajudem amb la mudança.", "Ells volen que els ajudem amb la mudança."),
           ("Quan era petit, estiuejava a casa dels oncles.", "Quan era petit, estiuejava a casa dels oncles.")],
    "en": [("She don't like the blue cars.", "She doesn't like the blue cars."),
           ("Well, anyway, we'll see you tomorrow.", "Well, anyway, we'll see you tomorrow."),
           ("He have told us what we had do.", "He has told us what we had to do."),
           ("When I was a kid, we used to live by the sea.", "When I was a kid, we used to live by the sea.")],
}


def load(weights_dir: Path) -> Any:
    from mlx_lm import load as load_lm

    return load_lm(str(weights_dir))


class Corrector:
    def __init__(self, bundle: Any, language: str) -> None:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        self.model, self.tokenizer = bundle
        self.language = language if language in _SYSTEM else "es"
        messages = [{"role": "system", "content": _SYSTEM[self.language]}]
        for a, b in _SHOTS[self.language]:
            messages += [{"role": "user", "content": a}, {"role": "assistant", "content": b}]
        mark = "@@FRASE@@"
        text = self.tokenizer.apply_chat_template([*messages, {"role": "user", "content": mark}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)
        before, self._after = text.split(mark)
        self._head = self.tokenizer.encode(before, add_special_tokens=False)
        self._cache = make_prompt_cache(self.model)  # la indicación se procesa una sola vez
        self.model(mx.array(self._head[:-1])[None], cache=self._cache)
        mx.eval([c.state for c in self._cache])

    def propose(self, sentence: str) -> str:
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.sample_utils import make_sampler

        ids = [self._head[-1], *self.tokenizer.encode(sentence + self._after, add_special_tokens=False)]
        limit = len(self.tokenizer.encode(sentence, add_special_tokens=False)) + 24
        out: list[int] = []
        for token, _ in generate_step(mx.array(ids), self.model, max_tokens=limit, prompt_cache=copy.deepcopy(self._cache),
                                      sampler=make_sampler(0.0)):
            if int(token) in self.tokenizer.eos_token_ids:
                break
            out.append(int(token))
        text = re.sub(r"<think>.*?</think>", "", self.tokenizer.decode(out), flags=re.S).strip()
        return text.split("\n")[0].strip().strip('"«»')

    def _hidden(self, ids: Any) -> Any:
        return getattr(self.model, "language_model", self.model).model(ids)

    def _project(self, hidden: Any) -> Any:
        text = getattr(self.model, "language_model", self.model)
        return text.lm_head(hidden) if "lm_head" in text else text.model.embed_tokens.as_linear(hidden)

    def natural(self, context: str, sentences: list[str], *, batch: int = 8) -> list[float]:
        """Log-probabilidad de cada frase detrás de ``context``."""
        import mlx.core as mx

        head = self.tokenizer.encode(f"Transcripción:\n{context[-120:]}".rstrip() + "\n", add_special_tokens=False)
        rows = [self.tokenizer.encode(s, add_special_tokens=False) for s in sentences]
        # Las frases solo se diferencian en un punto: lo de antes es igual en todas y lo muy posterior casi no cambia.
        same = 0
        while all(len(r) > same + 1 and r[same] == rows[0][same] for r in rows):
            same += 1
        out: list[float] = []
        for k in range(0, len(rows), batch):
            part = rows[k : k + batch]
            size = max(len(r) for r in part)
            ids = mx.array([[*head, *r, *([0] * (size - len(r)))] for r in part])
            hidden = self._hidden(ids[:, :-1])[:, len(head) + same - 1 :]
            logits = self._project(hidden).astype(mx.float32)
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            target = ids[:, len(head) + same :]
            picked = mx.take_along_axis(logp, target[..., None], axis=-1)[..., 0]
            mask = mx.array([[1.0] * (len(r) - same) + [0.0] * (size - len(r)) for r in part])
            total = (picked * mask).sum(axis=1)
            mx.eval(total)
            out += [float(v) for v in total]
        return out

    # ------------------------------------------------------------------ una frase

    def correct(self, words: list[str], context: str = "") -> list[dict[str, Any]]:
        """Cambios de una frase: ``start``, ``end`` (posiciones en ``words``), ``words`` y ``gain``."""
        owner: list[int | None] = list(range(len(words)))  # de qué palabra original viene cada una
        now = list(words)
        gains: list[tuple[set[int], float]] = []
        for _ in range(ROUNDS):
            chosen = self._round(now, context)
            if not chosen:
                break
            for e, gain in sorted(chosen, key=lambda c: -c[0].start):
                touched = {o for o in owner[e.start : e.end] if o is not None}
                gains.append((touched, gain))
                keep = owner[e.start : e.end]
                new_owner = [keep[min(j, len(keep) - 1)] if keep else None for j in range(len(e.words))]
                now[e.start : e.end] = list(e.words)
                owner[e.start : e.end] = new_owner
        out = []
        for e in rules.split(words, now):
            e = rules.with_marks(words, e)
            gain = max((g for t, g in gains if t & set(range(e.start, e.end)) or (e.start == e.end)), default=0.0)
            out.append({"start": e.start, "end": e.end, "words": list(e.words), "gain": round(gain, 2)})
        return out

    def _round(self, words: list[str], context: str) -> list[tuple[rules.Edit, float]]:
        lang = self.language
        taken: list[tuple[rules.Edit, float]] = [(rules.with_marks(words, e), 99.0) for e in rules.sure_edits(words, lang)]
        # --- lo que propone el modelo, cambio a cambio
        proposal = self.propose(" ".join(words)).split()
        edits = [rules.with_marks(words, e) for e in rules.split(words, proposal)]
        edits = [e for e in edits if rules.admissible(words, e, lang) and not _clash(e, taken)]
        if edits:
            full = rules.apply(words, edits)
            without = [rules.apply(words, [o for o in edits if o is not e]) for e in edits]
            scores = self.natural(context, [" ".join(full), *[" ".join(w) for w in without]])
            for e, alone in zip(edits, scores[1:], strict=True):
                swap = e.words and e.end > e.start and not rules.same_kind(words[e.start : e.end], list(e.words), lang)
                if scores[0] - alone >= (NEED_SWAP if swap else NEED_MODEL):
                    taken.append((e, scores[0] - alone))
        # --- alternativas por sistema, sobre la frase ya corregida
        base = rules.apply(words, [e for e, _ in taken])
        if base != words:
            return taken  # la siguiente vuelta las prueba
        options = [rules.with_marks(words, e) for e in rules.candidates(words, lang)]
        if options:
            scores = self.natural(context, [" ".join(words), *[" ".join(rules.apply(words, [e])) for e in options]])
            ranked = sorted(zip(options, scores[1:], strict=True), key=lambda p: -p[1])
            for e, value in ranked:
                if value - scores[0] < NEED_RULE:
                    break
                if not _clash(e, taken):
                    taken.append((e, value - scores[0]))
        return taken


def _clash(e: rules.Edit, taken: list[tuple[rules.Edit, float]]) -> bool:
    return any(e.start < o.end and o.start < e.end or (e.start == e.end and o.start <= e.start <= o.end)
               or (o.start == o.end and e.start <= o.start <= e.end) for o, _ in taken)


def correct_all(bundle: Any, sentences: list[list[str]], language: str,
                progress: Callable[[float], None]) -> list[list[dict[str, Any]]]:
    import mlx.core as mx

    worker = Corrector(bundle, language)
    out: list[list[dict[str, Any]]] = []
    context = ""
    for k, words in enumerate(sentences):
        edits = worker.correct(words, context) if len(words) >= 2 else []
        out.append(edits)
        fixed = rules.apply(words, [rules.Edit(e["start"], e["end"], tuple(e["words"])) for e in edits])
        context = " ".join(fixed)[-300:]
        mx.clear_cache()
        progress((k + 1) / max(1, len(sentences)))
    return out
