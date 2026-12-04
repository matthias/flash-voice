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

# Abbreviations (abbreviations-de.json, scripts/build_abbreviations.py): "_letters" are spelled letter by letter, each
# letter a word of its own for the voice (ÖBB, AMS, ORF, VfGH); "_words" are read as a word (NATO, UNO, ZIB). One that
# neither lists is spelled if it is 2 capitals (TV, KI; not a short word such as GO or a Roman numeral), 3 capitals
# that cannot be said as a syllable and are no German word (IBM, XQJ; not ONE, SKY, BIG, UHR), has two or more
# capitals and no vowel (BMW, GmbH), or is 4 to 6 capitals that end in three consonants (ÖAMTC). Any other word in
# capitals (NATO, WIEN, DIE, ONE in "Google ONE") is read as if only its first letter were a capital.
_ABBREVIATIONS = json.loads((HERE / "abbreviations-de.json").read_text(encoding="utf-8"))
SPELLED, AS_WORD = (frozenset(_ABBREVIATIONS[k].split()) for k in ("_letters", "_words"))
LETTERS = {"a": "ɑː", "b": "b eː", "c": "ts eː", "d": "d eː", "e": "eː", "f": "ɛ f", "g": "ɡ eː", "h": "h ɑː", "i": "iː",
           "j": "j ɔ t", "k": "k ɑː", "l": "ɛ l", "m": "ɛ m", "n": "ɛ n", "o": "oː", "p": "p eː", "q": "k uː", "r": "ɛ ɾ",
           "s": "ɛ s", "t": "t eː", "u": "uː", "v": "f aʊ", "w": "v eː", "x": "ɪ k s", "y": "y p s ɪ l ɔ n", "z": "ts ɛ t",
           "ä": "ɛː", "ö": "øː", "ü": "yː", "ß": "ɛ s ts ɛ t"}
LETTERS_AUSTRIAN = {"j": "j eː", "q": "k v eː"}
_VOWEL_LETTERS = set("aeiouäöüy")
_CAPITALS = re.compile(r"[A-ZÄÖÜ]+")
_NOT_SPELLED = re.compile(r"[IVX]+|AB|AM|AN|DA|DU|EI|ER|ES|IM|IN|JA|JE|OB|SO|UM|WO|ZU"
                          r"|BE|BY|DO|GO|HI|IS|ME|MY|NO|OF|OH|ON|TO|UP|WE")          # and English ones
# three capitals that can be said as one or two syllables: C = a consonant, V = a vowel (Y at the start is a consonant)
_C, _V = "[BCDFGHJKLMNPQRSTVWXZ]", "[AEIOUÄÖÜY]"
_SYLLABLE = re.compile(rf"(?:Y|{_C})(?:{_V}(?:{_C}|{_V}))|{_V}(?:{_V}{_C}|{_C}{_V})"
                       r"|(?:S[CKLMNPTW]|[BDFGKPTW]R|[BCFGKPS]L|[CPST]H|TW|QU|KN)" + _V +
                       rf"|{_V}(?:LL|FF|SS|DD|GG|NN|TT|CK|SK|ST|NT|ND|LT|LD|RT|RD|RM|RN|NG|NK|FT|CT|PT|MP|LF|LM|LK|CH|X.?)")

# Larger dictionaries, looked up after the hand-written lists and before the model (same notation; lower-case words):
#   "_austrian": true   Austrian standard readings, only with the Austrian accent on; as written or capitalised
#                       (austrian-wiktionary-de.json: 767 words German Wiktionary marks as said differently in
#                       Austria - Musik, Tabak, Garage, Chef, Kanapee; scripts/build_austrian.py; CC BY-SA 4.0)
#   "_fallback": true   words no German source knows, in any case, last before the model
#                       (en-cmudict.json: 98,184 English words from CMUdict, in German phones: Firefox, Dropbox)
#   neither             both accents, as written or capitalised
#   "_known": "a b c"   German words without a reading, for the compound split (known-de.json: lemmas and forms of German
#                       Wiktionary, CC BY-SA 4.0); every word of a dictionary that is not "_fallback" is known as well
# APPTOR_G2P_DICTIONARIES: the files to load, separated by the path separator (":" or ";"); "none" loads none.
# Not set: austrian-wiktionary-de.json, known-de.json and en-cmudict.json next to this file.
DICTIONARIES = os.environ.get("APPTOR_G2P_DICTIONARIES")


def _dictionaries():
    """-> (both accents, Austrian only, fallback), each {word: phones}; read on the first word that needs them."""
    if "dictionaries" not in _state:
        if DICTIONARIES is None:
            paths = [p for p in (HERE / "austrian-wiktionary-de.json", HERE / "known-de.json", HERE / "en-cmudict.json")
                     if p.is_file()]
        else:
            paths = [Path(p) for p in DICTIONARIES.split(os.pathsep) if p and p != "none"]
        plain, austrian, fallback, known = {}, {}, {}, set()
        for path in paths:
            table = json.loads(path.read_text(encoding="utf-8"))
            into = fallback if table.get("_fallback") else austrian if table.get("_austrian") else plain
            into.update((word, phones) for word, phones in table.items() if not word.startswith("_"))
            if not table.get("_fallback"):
                known.update(word.lower() for word in table if not word.startswith("_"))
                known.update(table.get("_known", "").lower().split())
        _state["dictionaries"] = plain, austrian, fallback
        _state["known"] = known
        _memo.clear()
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
        if unit and unit != "|":                         # "|": a word break for the voice, see _said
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


def _spelled(w, austrian=False):
    """An abbreviation that is said letter by letter -> its letters as words, each with a main stress (that is how
    they are said, and the voice takes its time for a stressed word), else None."""
    if _NOT_SPELLED.fullmatch(w) or _entry(w, austrian, german=True) or w.lower() in _ENGLISH_LOWER:
        return None                                      # a short word, a Roman numeral; the hand-written lists win
    if w not in SPELLED:
        if w in AS_WORD or not 2 <= len(w) <= 6 or any(c.lower() not in LETTERS for c in w):
            return None
        capitals = sum(c.isupper() for c in w)
        vowels = [c.lower() in _VOWEL_LETTERS for c in w]
        _dictionaries()
        short = _CAPITALS.fullmatch(w) and (len(w) == 2 or (len(w) == 3 and not _SYLLABLE.fullmatch(w)
                                                             and w.lower() not in _state["known"]))
        if not (short
                or (capitals >= 2 and not any(vowels))
                or (_CAPITALS.fullmatch(w) and len(w) >= 4 and not any(vowels[-3:]))):
            return None
    out = []
    for k, c in enumerate(w.lower()):
        units = _units((austrian and LETTERS_AUSTRIAN.get(c)) or LETTERS[c])
        vowel = next(i for i, (u, _) in enumerate(units) if u[0] in "aeiouyøɑɛɪɔ")
        units[vowel] = (units[vowel][0], 1)
        out.append(units)
    return out


def word(w, austrian=False):
    """One written word -> [(phone, stress), ...]."""
    letters = _spelled(w, austrian)
    if letters:
        return [u for letter in letters for u in letter]
    if len(w) > 1 and _CAPITALS.fullmatch(w) and not _entry(w, austrian):
        w = w.capitalize()                               # the model garbles words in capitals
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


# Compounds. A word a list has is split only where its entry marks a compound (a secondary stress: Kaffeehaus,
# Milchschaum; not Generation). A word no list has (Kaffeehauskultur, Arbeitsmarkt) is split into the fewest known
# parts; a name that ends in a place word (Mariahilferstraße, Koralmbahn, Stephansdom) into its front, read by the
# model as one piece, and that word. Main stress on the first part, the rest secondary. Austrian: the parts are handed to the voice as separate words (Kaffee | haus),
# so the first part keeps its full length. Without known words (APPTOR_G2P_DICTIONARIES=none) nothing is split.
_SHORT = re.compile(r"(dom|hof|weg|see|tor|amt|rat|bad|tag|bau|eck|ort|zug|bus|bahn)$", re.I)   # 3-letter last parts
_NO_PART = re.compile(r"(innen|heit|keit|schaft|chen|lein|ling|ungen|nisse|lich|isch|bar|sam|haft|los|lose|losen|ende|end"
                      r"|erin|erinnen|ation|ationen|ismus|ität)$", re.I)
_PLACE = re.compile(r"(straße|strasse|gasse|platz|bahn|dom|berg|burg|dorf|tal|see|hof|brücke|markt|park|weg|tunnel"
                    r"|kirche|steig|ring|kai|alm|alpe|tor|bach|feld|wald|stadt|land)$", re.I)
_LINKS = ("", "s", "n", "en", "es")
_LINK_UNITS = {"": [], "s": [("s", 0)], "n": [("n", 0)], "en": [("ə", 0), ("n", 0)], "es": [("ə", 0), ("s", 0)],
               "er": [("ɜ", 0)], "r": []}
_memo = {}


def _cap(w):
    return w[:1].upper() + w[1:]


def _entry(w, austrian, german=False):
    """The reading a list has for w (not the model's), or None. ``german``: not from the lists of English words."""
    plain, austrian_only, fallback = _dictionaries()
    e = ((austrian and (AUSTRIAN.get(w) or _listed(austrian_only, w))) or _EXCEPTIONS_ANY_CASE.get(w)
         or _listed(plain, w))
    return e if e or german else _ENGLISH_LOWER.get(w.lower()) or fallback.get(w.lower())


def _best(w, last, known):
    """The best split of w into known parts: fewest parts, then without linking letters, then the most even.
    -> (parts as [(part, link), ...], links, shortest part) or None."""
    key = (w, last)
    if key in _memo:
        return _memo[key]
    out = None
    if w.lower() in known and (len(w) >= 4 or (last and _SHORT.fullmatch(w))):
        out = ([(w, "")], 0, len(w))
    else:
        for rank, link in enumerate(_LINKS):
            for i in range(len(w) - 3, 3 + len(link), -1):
                head, tail = w[:i], w[i:]
                if (link and not head.endswith(link)) or _NO_PART.fullmatch(tail):
                    continue
                h = head[:-len(link)] if link else head
                if len(h) < 4 or h.lower() not in known:
                    continue
                rest = _best(_cap(tail), True, known)
                if not rest:
                    continue
                c = ([(h, link)] + rest[0], rest[1] + (1 if rank else 0), min(len(h), rest[2]))
                if not out or len(c[0]) < len(out[0]) or (len(c[0]) == len(out[0]) and
                                                          (c[1] < out[1] or (c[1] == out[1] and c[2] >= out[2]))):
                    out = c
    _memo[key] = out
    return out


def _split(w, austrian, front=False):
    """-> [(part, link), ...]; one element without a link: not split. ``front``: w is the front of a place name."""
    _dictionaries()
    known = _state["known"]
    if len(w) < 8 or not known:
        return [(w, "")]
    e = _entry(w, austrian)
    if e:                                                # listed: only a marked compound, into known parts
        if "ˌ" not in e or not _entry(w, austrian, german=True):     # (not an English one: Theobald)
            return [(w, "")]
        had = w.lower() in known
        known.discard(w.lower())                         # its parts, not the word itself
        _memo.clear()
        b = _best(w, False, known)
        if had:
            known.add(w.lower())
        _memo.clear()
        return b[0] if b and len(b[0]) > 1 else [(w, "")]
    if w.lower() in known:                               # known, no entry: the model reads it as one word
        return [(w, "")]
    if front and w.endswith("er"):                       # -er of a place (Mariahilfer, Landstraßer): the place, the ending
        for stem, link in ((w[:-2], "er"), (w[:-1], "r")):
            if len(stem) >= 4 and (stem.lower() in known or _best(stem, False, known)):
                return [(stem, link)]
    b = _best(w, False, known)
    if b and len(b[0]) == 2:
        return b[0]
    # a name: unknown front + a place word; it beats a split into 3 or more parts when that word has 5+ letters
    # (Mariahilfer|straße, not Mariahilf|erst|raße)
    m = _PLACE.search(w) if w[:1].isupper() else None
    if m and m.start() >= 4 and m[0].lower() in known and not (b and len(m[0]) < 5):
        return [(w[:m.start()], ""), (_cap(m[0]), "")]
    return b[0] if b else [(w, "")]


def _part_units(parts, read):
    """The parts' units, one list per part: main stress only on the first part, linking letters added."""
    out = []
    for k, (part, link) in enumerate(parts):
        u = [(x, 2 if k and s == 1 else s) for x, s in read(_cap(part) if k else part)]
        if link == "r" and u and u[-1][0] == "ə":        # Landstraße + r
            u[-1] = ("ɜ", 0)
        out.append(u + _LINK_UNITS[link])
    return out


def _is_split(parts):
    return len(parts) > 1 or bool(parts[0][1])


def _word(w, austrian=False):
    """Hochdeutsch: a compound no list has is read part by part and joined to one word."""
    if not austrian and not _entry(w, False):
        parts = _split(w, False)
        if _is_split(parts):
            return [u for part in _part_units(parts, _word1) for u in part]
    return _word1(w, austrian)


def _word1(w, austrian=False):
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
            first = _word1(w[:-len(suffix)], austrian)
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


def _said(w, austrian):
    """One word -> its words for the voice: a reading of austrian-de.json with " | " in it is said as separate
    words (Koralm: Kor | alm, so the r does not open the next syllable)."""
    reading = AUSTRIAN.get(w) if austrian else None
    if reading and "|" in reading:
        return [_units(part) for part in reading.split("|")]
    return [word(w, austrian)]


def words(piece, austrian=False):
    """A text piece (normalized, no punctuation) -> words as lists of (phone, stress), like espeak_words."""
    out = []
    for w in piece.split():
        letters = _spelled(w, austrian)
        if letters:
            out += letters
            continue
        if not austrian:
            out.append(word(w))
            continue
        parts = []
        for k, (part, link) in enumerate(_split(w, True)):
            sub = _split(_cap(part) if k else part, True, front=not k)   # a part that is itself a marked compound
            if _is_split(sub):                               # (Kaffeehaus|kultur -> Kaffee|haus|kultur)
                sub[-1] = (sub[-1][0], link or sub[-1][1])
                parts += sub
            else:
                parts.append((part, link))
        if not _is_split(parts):
            out += _said(w, True)
            continue
        for k, (part, link) in enumerate(parts):         # as _part_units, a part may be several words
            said = [[(x, 2 if k and s == 1 else s) for x, s in u] for u in _said(_cap(part) if k else part, True)]
            if link == "r" and said[-1] and said[-1][-1][0] == "ə":
                said[-1][-1] = ("ɜ", 0)
            said[-1] = said[-1] + _LINK_UNITS[link]
            out += said
    return [u for u in out if u]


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
