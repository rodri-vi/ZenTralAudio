"""Corrección gramatical: qué cambios se admiten y qué alternativas se prueban. Python puro.

El modelo de lenguaje propone una frase corregida; aquí se parte en cambios sueltos y se descartan los que no
son correcciones (cambiar una palabra por otra parecida en significado, quitar contenido, añadir ideas). Además
se proponen alternativas que el modelo suele pasar por alto (concordancia del artículo, «una aula», «andé»…).
Quién decide si un cambio mejora la frase es ``grammar_mlx``, midiendo lo natural que suena con y sin él.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher


@dataclass(frozen=True)
class Edit:
    """Palabras ``[start, end)`` que pasan a ser ``words`` (vacío: sobran)."""

    start: int
    end: int
    words: tuple[str, ...]
    sure: bool = False  # regla segura: no hace falta medir


def bare(word: str) -> str:
    return re.sub(r"[^\w'’-]", "", word.lower(), flags=re.UNICODE).replace("’", "'").strip("-")


def plain(word: str) -> str:
    keep = bare(word).replace("ñ", "\0").replace("ç", "\1")
    keep = "".join(c for c in unicodedata.normalize("NFKD", keep) if not unicodedata.combining(c))
    return keep.replace("\0", "ñ").replace("\1", "ç")


FUNCTION = {
    "es": set("""el la los las lo un una unos unas al del a ante bajo con contra de desde en entre hacia hasta para por
        según sin sobre tras durante mediante que quien quienes cual cuales cuyo cuya cuyos cuyas donde cuando como
        cuanto cuanta cuantos cuantas y e o u ni pero sino aunque porque si pues mas no sí me te se nos os le les lo mi
        tu su mis tus sus nuestro nuestra nuestros nuestras vuestro vuestra vuestros vuestras mío mía míos mías tuyo tuya
        tuyos tuyas suyo suya suyos suyas este esta estos estas ese esa esos esas aquel aquella aquellos aquellas esto
        eso aquello yo tú él ella ello nosotros nosotras vosotros vosotras ellos ellas mí ti sí conmigo contigo consigo
        muy más menos tan tanto tanta tantos tantas todo toda todos todas otro otra otros otras mucho mucha muchos muchas
        poco poca pocos pocas algún alguna algunos algunas ningún ninguna cada qué quién cuál dónde cuándo cómo ya también
        he has ha hemos habéis han había habías habíamos habíais habían hubo hubieron haya hayan hay es son era eran fue
        fueron está están estaba estaban ser estar sea sean""".split()),
    "ca": set("""el la els les lo un una uns unes al del dels als a amb de des en entre fins per sense sobre que qui on quan
        com i o ni però sinó encara perquè si doncs no em et es ens us li els me te se nos vos ho hi ne meu teu seu meva
        teva seva meus teus seus aquest aquesta aquests aquestes aquell aquella aquells aquelles això allò jo tu ell ella
        nosaltres vosaltres ells elles molt més menys tan tot tota tots totes altre altra altres he has ha hem heu han
        havia havies havien hi és són era eren va van vaig vam està estan estava""".split()),
    "en": set("""the a an of to in on at by for with from into about over under between through during and or but nor so yet
        if because although while that which who whom whose where when how what i you he she it we they me him her us them
        my your his its our their mine yours this these those is am are was were be been being have has had do does did
        will would can could shall should may might must not no more most less least much many few some any every each
        all both other another than then there here""".split()),
}

# Formas de un mismo verbo que no comparten raíz.
_FAMILIES = {
    "es": ["voy vas va vamos vais van iba ibas íbamos ibais iban fui fuiste fue fuimos fuisteis fueron vaya vayas vayamos "
           "vayan fuera fueras fuéramos fueran fuese iré irá iremos irán iría irían ido yendo ir ve id",
           "soy eres es somos sois son era eras éramos erais eran fui fuiste fue fuimos fueron sea seas seamos sean fuera "
           "fueran fuese será serán sería serían sido siendo ser estoy estás está estamos están estaba estaban estuvo "
           "estuvieron esté estén estuviera estuvieran estado estar",
           "he has ha hemos habéis han hay había habías habíamos habían hube hubo hubieron haya hayas hayamos hayan "
           "hubiera hubieras hubiéramos hubieran hubiese hubiesen habrá habrán habría habrían habido haber haiga haigan",
           "hago haces hace hacemos hacen hacía hacían hice hizo hicimos hicieron haga hagan hiciera hicieran hará harán "
           "haría harían hecho haciendo hacer haz hací hació",
           "digo dices dice decimos dicen decía decían dije dijo dijimos dijeron diga digan dijera dijeran dirá dirían "
           "dicho diciendo decir di dijiste dijistes",
           "puedo puedes puede podemos pueden podía podían pude pudo pudimos pudieron pueda puedan pudiera pudieran podrá "
           "podría podrían podido pudiendo poder",
           "pongo pones pone ponemos ponen ponía ponían puse puso pusimos pusieron ponga pongan pusiera pusieran pondrá "
           "pondría puesto poniendo poner",
           "tengo tienes tiene tenemos tenéis tienen tenía tenías teníamos tenían tuve tuvo tuvimos tuvieron tenga tengas "
           "tengan tuviera tuvieras tuvieran tuviese tendrá tendrán tendría tendrías tendrían tenido teniendo tener",
           "vengo vienes viene venimos vienen venía venían vine vino vinimos vinieron venga vengan viniera vinieran vendrá "
           "vendrán vendría venido viniendo venir",
           "quiero quieres quiere queremos quieren quería querían quise quiso quisimos quisieron quiera quieran quisiera "
           "quisieran querrá querría querido queriendo querer",
           "sé sabes sabe sabemos saben sabía sabían supe supo supimos supieron sepa sepan supiera supieran sabrá sabría "
           "sabido sabiendo saber",
           "veo ves ve vemos ven veía veían vi vio vimos vieron vea vean viera vieran verá vería visto viendo ver",
           "doy das da damos dan daba daban di dio dimos dieron dé den diera dieran dará daría dado dando dar",
           "traigo traes trae traemos traen traía traje trajo trajeron traiga trajera traerá traído traer",
           "bueno buena buenos buenas buen mejor mejores", "malo mala malos malas mal peor peores",
           "grande grandes gran mayor mayores", "pequeño pequeña pequeños pequeñas menor menores",
           "a al", "de del", "y e", "o u", "tan tanto", "muy mucho mucha"],
    "ca": ["vaig vas va anem aneu van anava anaven aniré anirà aniria vagi vagin anés anat anant anar",
           "soc sóc ets és som sou són era eren seré serà seria sigui siguin fos fossin sigut estat ser",
           "he has ha hem heu han havia havien haurà hauria hagi hagin hagués haver", "faig fas fa fem feu fan feia feien "
           "faré farà faria faci facin fes fet fer", "tinc tens té tenim teniu tenen tenia tenien tindré tindrà tindria "
           "tingui tinguin tingués tingut tenir", "puc pots pot podem poden podia podien podré podrà podria pugui pogués "
           "pogut poder", "vull vols vol volem volen volia volien voldria vulgui volgués volgut voler"],
    "en": ["go goes went gone going", "be am is are was were been being", "have has had having", "do does did done doing",
           "say says said saying", "see sees saw seen seeing", "come comes came coming", "take takes took taken taking",
           "give gives gave given giving", "get gets got gotten getting", "know knows knew known knowing", "think thinks "
           "thought thinking", "tell tells told telling", "good better best well", "bad worse worst", "much more most many",
           "little less least", "buy buys bought buying", "bring brings brought bringing", "eat eats ate eaten eating"],
}
_FAMILY = {lang: [set(g.split()) for g in groups] for lang, groups in _FAMILIES.items()}


_PERFECT = {"es": set("he has ha hemos habéis han había habías habíamos habían".split()),
            "ca": set("he has ha hem heu han havia havies havíem havien".split())}


def similar(a: str, b: str, language: str) -> bool:
    """¿Es ``b`` otra forma de ``a``? (género, número, tiempo, persona)."""
    x, y = plain(a), plain(b)
    if x == y:
        return True
    if any(bare(a) in g and bare(b) in g for g in _FAMILY.get(language, ())):
        return True
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    if n >= 3 and n >= 0.5 * max(len(x), len(y)):
        return True
    # «vuelvo / volví», «pido / pedimos», «mano / manos»: casi todas las letras coinciden.
    return min(len(x), len(y)) >= 4 and x[0] == y[0] and SequenceMatcher(a=x, b=y, autojunk=False).ratio() >= 0.72


def same_kind(old: list[str], new: list[str], language: str) -> bool:
    """Palabras pequeñas de la misma familia (el/la, del/de la, ha/han), no «las» por «sus»."""
    a, b = " ".join(bare(w) for w in old), " ".join(bare(w) for w in new)
    return any(a in g and b in g for g in _SETS.get(language, [])) or len(old) != len(new) or all(
        bare(x) == bare(y) or similar(x, y, language) for x, y in zip(old, new, strict=True))


def small(word: str, language: str) -> bool:
    return bare(word) in FUNCTION.get(language, set())


def split(old: list[str], new: list[str]) -> list[Edit]:
    """Cambios sueltos para pasar de ``old`` a ``new`` (la puntuación no cuenta)."""
    sm = SequenceMatcher(a=[bare(w) for w in old], b=[bare(w) for w in new], autojunk=False)
    out: list[Edit] = []
    for tag, i0, i1, j0, j1 in sm.get_opcodes():
        if tag == "equal":
            continue
        out.append(Edit(i0, i1, tuple(new[j0:j1])))
    return out


def apply(words: list[str], edits: list[Edit]) -> list[str]:
    out, at = [], 0
    for e in sorted(edits, key=lambda e: (e.start, e.end)):
        out += words[at : e.start]
        out += e.words
        at = e.end
    return out + words[at:]


def admissible(words: list[str], e: Edit, language: str) -> bool:
    """¿Es una corrección, y no otra manera de decirlo?"""
    old = [bare(w) for w in words[e.start : e.end]]
    new = [bare(w) for w in e.words]
    if any(re.search(r"\d", w) for w in [*old, *new]) and [w for w in old if re.search(r"\d", w)] != [
            w for w in new if re.search(r"\d", w)]:
        return False
    if len(new) > len(old) + 2:
        return False
    had, has = set(old) & _PERFECT.get(language, set()), set(new) & _PERFECT.get(language, set())
    if bool(had) != bool(has) and len(old) > 1 and new:  # «hemos llegado» → «llegamos»: otro tiempo, no un error
        return False
    if not new:  # sobra: palabras pequeñas o dichas dos veces
        near = [bare(w) for w in [*words[max(0, e.start - 7) : e.start], *words[e.end : e.end + 7]]]
        loose = [w for w in old if not small(w, language) and w not in near]
        return len(loose) <= (1 if len(old) >= 2 else 0) and all(len(w) <= 4 for w in loose) and len(old) <= 7
    if not old:  # falta: solo palabras pequeñas
        return all(small(w, language) for w in new)
    used: set[int] = set()
    for w in old:
        if small(w, language):
            continue
        k = next((j for j, v in enumerate(new) if j not in used and similar(w, v, language)), None)
        if k is None:
            return False
        used.add(k)
    return all(j in used or small(v, language) or any(similar(w, v, language) for w in old) for j, v in enumerate(new))


def with_marks(words: list[str], e: Edit) -> Edit:
    """Conserva signos y mayúscula inicial de lo que se sustituye."""
    if not e.words or e.start == e.end:
        return Edit(e.start, e.end, tuple(w.strip("¿?¡!.,;:…\"«»()") for w in e.words), e.sure)
    first, last = words[e.start], words[e.end - 1]
    new = [w.strip("¿?¡!.,;:…\"«»()") for w in e.words]
    lead = re.match(r"^[¿¡«\"(]*", first).group(0)  # type: ignore[union-attr]
    tail = re.search(r"[?!.,;:…»\")]*$", last).group(0)  # type: ignore[union-attr]
    start = first[len(lead):]
    if start[:1].isupper() and (len(start) == 1 or not start.isupper()):
        new[0] = new[0][:1].upper() + new[0][1:]
    elif start[:1].islower():
        new[0] = new[0][:1].lower() + new[0][1:]
    new[0] = lead + new[0]
    new[-1] = new[-1] + tail
    return Edit(e.start, e.end, tuple(new), e.sure)


# --------------------------------------------------------------------------- alternativas que se prueban

_ES_SETS = [
    ["el", "la", "los", "las"], ["un", "una", "unos", "unas"], ["este", "esta", "estos", "estas"],
    ["ese", "esa", "esos", "esas"], ["aquel", "aquella", "aquellos", "aquellas"],
    ["del", "de la", "de los", "de las"], ["al", "a la", "a los", "a las"],
    ["nuestro", "nuestra", "nuestros", "nuestras"], ["mucho", "mucha", "muchos", "muchas"],
    ["otro", "otra", "otros", "otras"], ["todo", "toda", "todos", "todas"], ["algún", "alguna", "algunos", "algunas"],
    ["le", "les"], ["mi", "mis"], ["su", "sus"], ["ha", "han"], ["está", "están"], ["era", "eran"], ["es", "son"],
    ["había", "habían"], ["fue", "fueron"],
]
_CA_SETS = [["el", "la", "els", "les"], ["un", "una", "uns", "unes"], ["aquest", "aquesta", "aquests", "aquestes"],
            ["del", "de la", "dels", "de les"], ["al", "a la", "als", "a les"], ["li", "els"], ["ha", "han"], ["és", "són"]]
_EN_SETS = [["a", "an"], ["is", "are"], ["was", "were"], ["has", "have"], ["this", "these"], ["that", "those"],
            ["do", "does"], ["much", "many"]]
_SETS = {"es": _ES_SETS, "ca": _CA_SETS, "en": _EN_SETS}

# Femeninas que empiezan por «a» tónica: «el aula», «un arma».
_TONIC_A = set("""aula agua alma arma área ala águila hacha hambre ama ancla ánima arpa asa ave hada habla haba alza
    ánfora arca aspa asta aura""".split())
_SURE_ES = {
    "haiga": "haya", "haigan": "hayan", "andé": "anduve", "andó": "anduvo", "andaron": "anduvieron", "andastes": "anduviste",
    "andamos": "", "preveyó": "previó", "preveyeron": "previeron", "conducí": "conduje", "condució": "condujo",
    "conducieron": "condujeron", "traducí": "traduje", "tradució": "tradujo", "producí": "produje", "produció": "produjo",
    "producieron": "produjeron", "satisfació": "satisfizo", "satisfacieron": "satisficieron", "deducí": "deduje",
    "reducí": "reduje", "redució": "redujo", "cabió": "cupo", "sabí": "supe", "ponió": "puso", "rompido": "roto",
    "escribido": "escrito", "abrido": "abierto", "cubrido": "cubierto", "decido": "", "volvido": "vuelto", "hacido": "hecho",
    "morido": "muerto", "ponido": "puesto", "vuélvamos": "volvamos", "querramos": "queramos",
}
_BESIDE = {"detrás", "delante", "encima", "debajo", "cerca", "lejos", "enfrente", "dentro", "fuera", "alrededor"}
_MINE = {"mío": "mí", "mía": "mí", "tuyo": "ti", "tuya": "ti", "suyo": "él", "nuestro": "nosotros", "vuestro": "vosotros"}
_DE_QUE = {"cuenta", "seguro", "segura", "seguros", "seguras", "alegro", "alegra", "acuerdo", "convencido", "convencida",
           "enterado", "enterada", "harto", "harta", "miedo", "ganas"}


# Adjetivos que suelen ir delante: cambian con el artículo («la nueva gimnasio»). Con otros podría ser el nombre.
_ADJECTIVES = {stem + end for stem in (
    "nuev viej buen mal primer segund tercer cuart ultim pequen mism propi antigu larg cort unic proxim pasad bonit hermos "
    "alt baj ciert medi sant rar car barat famos divers distint verdader supuest futur extens ampli magnific precios").split()
    for end in ("o", "a", "os", "as")}


def sure_edits(words: list[str], language: str) -> list[Edit]:
    """Reglas del castellano que no admiten duda."""
    if language != "es":
        return []
    out: list[Edit] = []
    tokens = [bare(w) for w in words]
    for i, w in enumerate(tokens):
        nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
        if _SURE_ES.get(w):
            out.append(Edit(i, i + 1, (_SURE_ES[w],), True))
        elif re.fullmatch(r"\w{2,}(aste|iste)s", w):
            out.append(Edit(i, i + 1, (w[:-1],), True))
        elif nxt in _TONIC_A and w in ("una", "la", "alguna", "ninguna"):
            swap = {"una": "un", "la": "el", "alguna": "algún", "ninguna": "ningún"}[w]
            if w == "la" and i > 0 and tokens[i - 1] in ("a", "de"):
                out.append(Edit(i - 1, i + 1, ("al" if tokens[i - 1] == "a" else "del",), True))
            else:
                out.append(Edit(i, i + 1, (swap,), True))
        elif w in ("contra", "entre", "mientras") and nxt in ("más", "menos") and i == 0:
            out.append(Edit(i, i + 1, ("cuanto",), True))
        elif w in _BESIDE and nxt in _MINE:
            out.append(Edit(i + 1, i + 2, ("de", _MINE[nxt]), True))
        elif w in ("más", "menos") and nxt in ("mejor", "peor", "mejores", "peores"):
            out.append(Edit(i, i + 1, (), True))
    return out


def _ending(noun: str) -> tuple[str, str]:
    """(género que sugiere, número) por la terminación; género «» si no dice nada."""
    core = plain(noun)
    many = core.endswith("s") and not core.endswith(("sis", "us"))
    stem = core[:-1] if many else core
    stem = stem[:-1] if many and stem.endswith("e") and len(stem) > 3 and stem[-2] not in "aeiou" else stem
    gender = "f" if stem.endswith("a") else "m" if stem.endswith("o") else ""
    return gender, "p" if many else "s"


def _worth_trying(group: list[str], key: str, noun: str) -> list[str]:
    """De las cuatro formas de un determinante, las que podrían ser mejores que la dicha delante de ``noun``."""
    at = group.index(key)
    gender, number = _ending(noun)
    mine = ("m" if at in (0, 2) else "f", "s" if at < 2 else "p")
    wanted = [k for k in range(4) if k != at]
    if number != mine[1]:
        wanted = [k for k in wanted if ("s" if k < 2 else "p") == number]
    else:
        wanted = [k for k in wanted if ("s" if k < 2 else "p") == number]
        if gender == mine[0]:
            return []  # concuerdan: no hay nada que probar
    return [group[k] for k in wanted]


def candidates(words: list[str], language: str) -> list[Edit]:
    """Alternativas que se miden: concordancia del artículo (y del adjetivo que lo sigue), «le/les», «de que»."""
    out: list[Edit] = []
    tokens = [bare(w) for w in words]
    sets = _SETS.get(language, [])
    for i, w in enumerate(tokens):
        pair = " ".join(tokens[i : i + 2])
        for group in sets:
            size = 2 if " " in pair and pair in group else 1 if w in group else 0
            if not size:
                continue
            key = pair if size == 2 else w
            k = i + size  # lo que sigue: adjetivo o nombre
            adjective = len(group) == 4 and k + 1 < len(tokens) and plain(words[k]) in _ADJECTIVES
            noun = tokens[k + 1] if adjective else tokens[k] if k < len(tokens) else ""
            if len(group) == 4:
                others = _worth_trying(group, key, noun) if noun and not small(noun, language) else []
            else:
                others = [o for o in group if o != key]
            for other in others:
                if adjective:
                    ends = {"m": "o", "f": "a"}["m" if group.index(other) in (0, 2) else "f"]
                    ends += "s" if group.index(other) >= 2 else ""
                    core = words[k].strip("¿?¡!.,;:…\"«»()")
                    out.append(Edit(i, k + 1, (*other.split(), re.sub(r"(os|as|o|a)$", ends, core))))
                out.append(Edit(i, i + size, tuple(other.split())))
            break
        if language == "es" and w in _DE_QUE and i + 1 < len(tokens) and tokens[i + 1] == "que":
            out.append(Edit(i + 1, i + 1, ("de",)))
    return out
