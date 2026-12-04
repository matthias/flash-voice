"""German words for the compound split of services/tinyvoca/g2p_de.py, from the German Wiktionary extract of kaikki.org
(https://kaikki.org/dewiktionary/, CC BY-SA 4.0): every German headword and every inflected form its tables list,
letters only, lower case, 3 to MAX letters. Only the words, no readings.

    python scripts/build_known.py de-extract.jsonl.gz services/tinyvoca/known-de.json
"""
import gzip
import json
import re
import sys

MAX = 16          # longer words are compounds of shorter ones
WORD = re.compile(r"[a-zäöüß]{3,%d}" % MAX)


def main(src, dest):
    known = set()
    with gzip.open(src, "rt", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("lang_code") != "de" or d.get("pos") in ("abbrev", "suffix", "prefix", "affix", "character", "symbol"):
                continue
            for w in [d.get("word", "")] + [x.get("form", "") for x in d.get("forms", [])]:
                w = w.lower()
                if WORD.fullmatch(w):
                    known.add(w)
    out = {"_": "German words for the compound split (g2p_de.py): only the words, no readings. Headwords and inflected "
                "forms of German Wiktionary (kaikki.org extract), CC BY-SA 4.0. scripts/build_known.py",
           "_known": " ".join(sorted(known))}
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(len(known), "words ->", dest)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
