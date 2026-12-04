"""apptor-tiny-tts German letter-to-sound front end without eSpeak NG (Apache 2.0).

A small model (convolutions + bidirectional GRU, CTC, ~3 MB ONNX) turns each written word into phones with stress,
in the same inventory and conventions as eSpeak NG "de", which the speech models were trained on. It was trained
on the eSpeak readings of ~480,000 words from the Common Voice German sentences, so it reproduces those readings
without needing the eSpeak program (GPL-3.0) at run time. Small hand-written lists (exceptions-de.json,
english-de.json, austrian-de.json, next to this file) win over the model; a larger dictionary (en-cmudict.json:
English words) comes after them and before the model.

    words(piece) -> [[(phone, stress), ...], ...]      # drop-in for tiny_voca.text.espeak_words
"""
import json
import re
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("APPTOR_G2P_MODEL", HERE / "apptor-g2p-de.onnx"))
MARKS = {"ˈ": 1, "ˌ": 2}


def _table(name):
    """A word list next to this file: {word: phones with stress marks, space separated}; "_" is its description."""
    table = json.loads((HERE / name).read_text(encoding="utf-8"))
    return {word: phones for word, phones in table.items() if not word.startswith("_")}


# Hand-written readings, used before the model: mostly first names and loan words, where the eSpeak readings (and so
# the model) are wrong. Data files, so a reading is added without touching the code:
#   exceptions-de.json   both accents; as written, lower case, upper case, capitalised
#   english-de.json      English words and technical terms read the German way; any case, after the exceptions
#   austrian-de.json     only with the Austrian accent on (austrian=True), before the exceptions
EXCEPTIONS = _table("exceptions-de.json")
ENGLISH = _table("english-de.json")
_ENGLISH_LOWER = {k.lower(): v for k, v in ENGLISH.items()}
# the same spellings as the web page's exceptions-de.json: as written, lower case, upper case, capitalised
_EXCEPTIONS_ANY_CASE = {v: p for k, p in reversed(list(EXCEPTIONS.items()))
                        for v in (k.lower(), k.upper(), k[:1].upper() + k[1:])}
_EXCEPTIONS_ANY_CASE.update(EXCEPTIONS)

AUSTRIAN = _table("austrian-de.json")

# Larger dictionaries, looked up after the hand-written lists and before the model (same notation; lower-case words):
#   "_austrian": true   Austrian standard readings, only with the Austrian accent on; as written or capitalised
#                       (austrian-wiktionary-de.json: 767 words German Wiktionary marks as said differently in
#                       Austria - Musik, Tabak, Garage, Chef, Kanapee; scripts/build_austrian.py; CC BY-SA 4.0)
#   "_fallback": true   words no German source knows, in any case, last before the model
#                       (en-cmudict.json: 98,184 English words from CMUdict, in German phones: Firefox, Dropbox)
#   neither             both accents, as written or capitalised
# APPTOR_G2P_DICTIONARIES: the files to load, separated by the path separator (":" or ";"); "none" loads none.
# Not set: austrian-wiktionary-de.json and en-cmudict.json next to this file.
DICTIONARIES = os.environ.get("APPTOR_G2P_DICTIONARIES")


def _dictionaries():
    """-> (both accents, Austrian only, fallback), each {word: phones}; read on the first word that needs them."""
    if "dictionaries" not in _state:
        if DICTIONARIES is None:
            paths = [p for p in (HERE / "austrian-wiktionary-de.json", HERE / "en-cmudict.json") if p.is_file()]
        else:
            paths = [Path(p) for p in DICTIONARIES.split(os.pathsep) if p and p != "none"]
        plain, austrian, fallback = {}, {}, {}
        for path in paths:
            table = json.loads(path.read_text(encoding="utf-8"))
            into = fallback if table.get("_fallback") else austrian if table.get("_austrian") else plain
            into.update((word, phones) for word, phones in table.items() if not word.startswith("_"))
        _state["dictionaries"] = plain, austrian, fallback
    return _state["dictionaries"]


def _listed(table, w):
    """A dictionary's reading of w: as written, or with a small first letter (the lists are in lower case)."""
    return table.get(w) or table.get(w[:1].lower() + w[1:])

# compounds ending in these words (Tomatensauce, Geburtsdatum): the first part as the model reads it, then this
# (a phone with ˈ = the main stress moves to this part: Hypothese, Synthese, Prothese)
SUFFIXES = (("saucen", "z oːˌ s ə n"), ("sauce", "z oːˌ s ə"), ("datums", "d ɑːˌ t ʊ m s"), ("datum", "d ɑːˌ t ʊ m"),
            ("thesen", "t eːˈ z ə n"), ("these", "t eːˈ z ə"))

_state = {}


def _load():
    if "session" not in _state:
        import onnxruntime as ort
        meta = json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        _state["session"] = ort.InferenceSession(str(MODEL), options, providers=["CPUExecutionProvider"])
        _state["chars"] = {c: i for i, c in enumerate(meta["chars"])}
        _state["units"] = meta["units"]
        _state["up"] = meta["up"]
        _state["max_len"] = meta["max_len"]
        _state["cache"] = {}
    return _state


def _units(text):
    out = []
    for unit in text.split():
        stress = 0
        for mark, level in MARKS.items():
            if mark in unit:
                stress = stress or level
                unit = unit.replace(mark, "")
        if unit:
            out.append((unit, stress))
    return out


def _kaffee(w, units):
    """"Kaffee" always with a long, stressed "ee" (as said in Austria; the unstressed eː came out short), also in
    compounds: Kaffeetasse -> main stress on the ee, Eiskaffee -> secondary stress on it."""
    if "kaffee" not in w.lower():
        return units
    phones = [u for u, _ in units]
    for i in range(len(phones) - 3):
        if phones[i:i + 4] == ["k", "a", "f", "eː"]:
            lead = w.lower().startswith("kaffee")
            out = [(u, 2 if lead and s == 1 else s) for u, s in units]
            out[i + 1] = ("a", 0)
            out[i + 3] = ("eː", 1 if lead else (units[i + 3][1] or 2))
            return out
    return units


def word(w, austrian=False):
    """One written word -> [(phone, stress), ...]."""
    units = _prim(w, _kaffee(w, _word(w, austrian)))
    return _austrian_rules(w, units) if austrian else units


def _prim(w, units):
    """Primzahl, Primfaktor (and compounds) with a long i, as in "prim" (the model said "Primm-zahl")."""
    if w.lower().startswith(("primzahl", "primfaktor")) and [u for u, _ in units[:3]] == ["p", "ɾ", "ɪ"]:
        units = list(units)
        units[2] = ("iː", units[2][1])
    return units


_IG_ICH = re.compile(r"ig(?=$|[^aeiouäöüy])|ich", re.I)


def _austrian_rules(w, units):
    """Austrian standard pronunciation, systematic (not word by word):
    - final -ig as [ik]: König, zwanzig, fertig, Möglichkeit (also before a consonant: -igkeit, -iglich, -igs)
    - s is voiceless: Sonne, sagen, Rose
    - Chem-, Chin-, Chir- with k: Chemotherapie, chinesisch, chirurgisch"""
    units = [("s" if u == "z" else u, st) for u, st in units]
    spelled = [m[0].lower() for m in _IG_ICH.finditer(w)]
    if "ig" in spelled:
        pairs = [i for i in range(len(units) - 1) if units[i][0] == "ɪ" and units[i + 1][0] == "ç"]
        if len(pairs) == len(spelled):   # one [ɪç] for each spelled -ig/-ich: change the -ig ones
            for i, sp in zip(pairs, spelled):
                if sp == "ig":
                    units[i + 1] = ("k", units[i + 1][1])
    if w.lower().startswith(("chem", "chin", "chir")) and units and units[0][0] in ("ç", "ʃ", "x"):
        units[0] = ("k", units[0][1])
    return units


def _word(w, austrian=False):
    if austrian and w in AUSTRIAN:
        return _units(AUSTRIAN[w])
    if w in _EXCEPTIONS_ANY_CASE:
        return _units(_EXCEPTIONS_ANY_CASE[w])
    if w.lower() in _ENGLISH_LOWER:
        return _units(_ENGLISH_LOWER[w.lower()])
    plain, austrian_only, fallback = _dictionaries()
    listed = (austrian and _listed(austrian_only, w)) or _listed(plain, w) or fallback.get(w.lower())
    if listed:
        return _units(listed)
    for suffix, phones in SUFFIXES:
        if w.lower().endswith(suffix) and len(w) > len(suffix) + 1:
            first = _word(w[:-len(suffix)], austrian)
            if "ˈ" in phones:   # the main stress is on the last part: the first part keeps no stress
                first = [(u, 0) for u, _ in first]
            return first + _units(phones)
    s = _load()
    cache = s["cache"]
    if w in cache:
        return cache[w]
    if len(w) > s["max_len"]:   # very long compound: read it in parts
        half = len(w) // 2
        result = word(w[:half]) + word(w[half:])
    else:
        ids = np.array([[s["chars"].get(c, 1) for c in w]], dtype=np.int64)
        logp = s["session"].run(None, {"chars": ids})[0][0]
        blank = len(s["units"])
        best = logp.argmax(-1)
        units, prev = [], None
        for b in best:
            if b != prev and b != blank:
                units.append(s["units"][b])
            prev = b
        result = _units(" ".join(units))
    if len(cache) < 100000:
        cache[w] = result
    return result


def words(piece, austrian=False):
    """A text piece (normalized, no punctuation) -> words as lists of (phone, stress), like espeak_words."""
    return [u for u in (word(w, austrian) for w in piece.split()) if u]


def phonemize(text, austrian=False):
    """Text -> tokens like tiny_voca.text.phonemize, with this model instead of eSpeak NG. ``austrian``: use the
    Austrian readings (AUSTRIAN) - for the accent switch of apptor-tiny-tts-at."""
    try:
        from tiny_voca.normalize_de import normalize as normalize_german, prepare
        from tiny_voca.text import chunks, normalize_text, tokenize
    except ImportError:   # flash-voice vendors the front end as "tinyvoca"
        from tinyvoca.normalize_de import normalize as normalize_german, prepare
        from tinyvoca.text import chunks, normalize_text, tokenize
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    pieces = [(True, p) if punct else (False, words(p, austrian))
              for punct, p in chunks(normalize_text(normalize_german(normalize_text(prepare(text)))))]
    return tokenize(pieces)
