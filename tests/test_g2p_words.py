"""Hand-written readings of services/tinyvoca/g2p_de.py (exceptions-de.json, english-de.json, austrian-de.json).
They are looked up before the letter-to-sound model, so this runs without apptor-g2p-de.onnx.

    PYTHONPATH=services python -m unittest discover -s tests
"""
import json
import os
import tempfile
import unittest
from pathlib import Path

from tinyvoca import g2p_de


def said(word, austrian=False):
    return " ".join(u + {0: "", 1: "ˈ", 2: "ˌ"}[s] for u, s in g2p_de.word(word, austrian))


class Words(unittest.TestCase):
    def test_german_words(self):
        self.assertEqual(said("Melange"), "m eː l ɔˈ ŋ ʃ")
        self.assertEqual(said("Melangen"), "m eː l ɔˈ ŋ ʃ ə n")
        self.assertEqual(said("Legende"), "l eː ɡ ɛˈ n d ə")
        self.assertEqual(said("Milchschaum"), "m ɪˈ l ç ʃ aʊˌ m")

    def test_any_case(self):
        for written in ("Musiker", "musiker", "MUSIKER"):
            self.assertEqual(said(written), "m uːˈ z ɪ k ɜ")
        for written in ("WordPress", "Wordpress", "wordpress"):
            self.assertEqual(said(written), "v œˈ ɐ t p r ɛ s")

    def test_austrian_accent_keeps_them(self):
        self.assertEqual(said("Melange", austrian=True), "m eː l ɔˈ ŋ ʃ")
        self.assertEqual(said("Musiker", austrian=True), "m uːˈ s ɪ k ɜ")   # s is voiceless in the Austrian accent

    def test_technical_terms(self):
        self.assertEqual(said("iOS"), "aɪ oː ɛˈ s")
        self.assertEqual(said("macOS"), "m ɛˈ k oː ɛˌ s")
        self.assertEqual(said("App"), "ɛˈ p")
        self.assertEqual(said("PDF"), "p eː d eː ɛˈ f")
        self.assertEqual(said("E-Mail"), "iːˈ m eː l")
        self.assertEqual(said("Wi-Fi"), said("WiFi"))

    def test_units(self):
        self.assertEqual(said("MB"), said("Megabyte"))
        self.assertEqual(said("GB"), said("Gigabyte"))
        self.assertEqual(said("KB"), said("Kilobyte"))
        self.assertEqual(said("TB"), said("Terabyte"))

    def test_data_files(self):
        for name, table in (("exceptions-de.json", g2p_de.EXCEPTIONS), ("english-de.json", g2p_de.ENGLISH),
                            ("austrian-de.json", g2p_de.AUSTRIAN)):
            written = json.loads((g2p_de.HERE / name).read_text(encoding="utf-8"))
            self.assertIn("_", written, name)                       # its description
            self.assertEqual(len(written) - 1, len(table), name)
            self.assertNotIn("_", table)
            for word, phones in table.items():
                self.assertEqual(phones, " ".join(phones.split()), word)   # phones separated by single spaces

    def test_dictionary(self):
        plain, austrian, fallback = g2p_de._dictionaries()
        self.assertEqual((len(plain), len(austrian), len(fallback)), (0, 767, 98184))
        # Wiktionary's Austrian readings: only with the accent on; s is voiceless there
        self.assertEqual(said("Musik", austrian=True), "m uː s ɪˈ k")
        self.assertEqual(said("Kanapee", austrian=True), "k a n a p eːˈ")
        self.assertEqual(said("Chef", austrian=True), "ʃ eːˈ f")
        self.assertEqual(said("Tabak", austrian=True), "t a b aˈ k")           # austrian-de.json has it too
        for word, phones in austrian.items():
            self.assertEqual(phones.count("ˈ"), 1, word)
        # CMUdict: any case, both accents
        for written in ("Firefox", "firefox", "FIREFOX"):
            self.assertEqual(said(written), fallback["firefox"])
        self.assertEqual(said("Dropbox", austrian=True), fallback["dropbox"])
        self.assertEqual(said("WordPress"), "v œˈ ɐ t p r ɛ s")          # english-de.json wins over CMUdict

    def test_dictionaries_by_flag(self):
        saved = g2p_de._state.pop("dictionaries", None), g2p_de.DICTIONARIES
        try:
            g2p_de.DICTIONARIES = "none"
            self.assertEqual(g2p_de._dictionaries(), ({}, {}, {}))
            with tempfile.TemporaryDirectory() as folder:
                austrian, plain = Path(folder, "at.json"), Path(folder, "plain.json")
                austrian.write_text(json.dumps({"_austrian": True, "marille": "m a r ɪˈ l ə", "melange": "m eː l ɑːˈ ŋ ʒ ə"}), encoding="utf-8")
                plain.write_text(json.dumps({"topfen": "t ɔˈ pf ə n"}), encoding="utf-8")
                g2p_de._state.pop("dictionaries")
                g2p_de.DICTIONARIES = os.pathsep.join((str(austrian), str(plain)))
                self.assertEqual(said("Marille", austrian=True), "m a r ɪˈ l ə")     # only with the accent, capitalised too
                self.assertEqual(said("Topfen"), "t ɔˈ pf ə n")                      # no flag: both accents
                self.assertEqual(said("Topfen", austrian=True), "t ɔˈ pf ə n")
                self.assertEqual(said("Melange", austrian=True), "m eː l ɔˈ ŋ ʃ")    # the hand-written lists win
        finally:
            g2p_de._state.pop("dictionaries", None)
            g2p_de.DICTIONARIES = saved[1]
            if saved[0] is not None:
                g2p_de._state["dictionaries"] = saved[0]

    def test_compounds(self):
        said_words = lambda text, austrian: [" ".join(u + {0: "", 1: "ˈ", 2: "ˌ"}[s] for u, s in w)
                                             for w in g2p_de.words(text, austrian)]
        saved = g2p_de._state.pop("dictionaries", None), g2p_de.DICTIONARIES
        try:
            with tempfile.TemporaryDirectory() as folder:
                words = Path(folder, "words.json")
                words.write_text(json.dumps({"_known": "generation", "kaffee": "k a f eː", "haus": "h aʊˈ s",
                                             "kultur": "k ʊ l t uːˈ ɾ"}),
                                 encoding="utf-8")
                g2p_de.DICTIONARIES = str(words)
                # Austrian: a marked compound of the lists and a word no list has, as separate words
                self.assertEqual(said_words("Kaffeehaus", True), ["k a f eːˈ", "h aʊˌ s"])
                self.assertEqual(said_words("Kaffeehauskultur", True), ["k a f eːˈ", "h aʊˌ s", "k ʊ l t uːˌ ɾ"])
                # Hochdeutsch: the parts joined to one word, main stress on the first
                self.assertEqual(said_words("Kaffeehaus", False), ["k a f eːˈ h aʊˌ s"])
                self.assertEqual(g2p_de._split("Generation", True), [("Generation", "")])     # known, not a compound
                self.assertEqual(g2p_de._split("Kulturhaus", True), [("Kultur", ""), ("Haus", "")])
                self.assertEqual(g2p_de._split("Kulturenhaus", True), [("Kultur", "en"), ("Haus", "")])
                g2p_de._state.pop("dictionaries")
                g2p_de.DICTIONARIES = "none"                                                  # no known words: no split
                self.assertEqual(said_words("Kaffeehaus", True), ["k a f eːˈ h aʊˌ s"])
        finally:
            g2p_de._state.pop("dictionaries", None)
            g2p_de.DICTIONARIES = saved[1]
            if saved[0] is not None:
                g2p_de._state["dictionaries"] = saved[0]

    def test_abbreviations(self):
        said_words = lambda text, austrian=True: " | ".join(" ".join(u + {0: "", 1: "ˈ", 2: "ˌ"}[s] for u, s in w)
                                                            for w in g2p_de.words(text, austrian))
        self.assertEqual(said_words("ÖBB"), "øːˈ | b eːˈ | b eːˈ")             # listed: letter by letter
        self.assertEqual(said_words("AMS"), "ɑːˈ | ɛˈ m | ɛˈ s")
        self.assertEqual(said_words("ORF", False), "oːˈ | ɛˈ ɾ | ɛˈ f")
        self.assertEqual(said_words("XQJ"), "ɪˈ k s | k v eːˈ | j eːˈ")        # not listed: 3 capitals, no German word
        self.assertEqual(said_words("XQJ", False), "ɪˈ k s | k uːˈ | j ɔˈ t")
        self.assertEqual(said_words("ÖAMTC"), "øːˈ | ɑːˈ | ɛˈ m | t eːˈ | ts eːˈ")
        self.assertEqual(said_words("VfGH"), "f aʊˈ | ɛˈ f | ɡ eːˈ | h ɑːˈ")
        self.assertEqual(said_words("PDF"), "p eː d eː ɛˈ f")                  # the hand-written lists win
        self.assertEqual(said_words("Koralm"), "k oːˈ ɐ | aˌ l m")             # " | " in a reading: separate words
        self.assertEqual(said("Koralm", austrian=True), "k oːˈ ɐ aˌ l m")
        self.assertEqual(said_words("Google ONE"), "ɡ uːˈ ɡ ə l | v aˈ n")     # a word in capitals, not letters
        self.assertEqual(said_words("USB"), "uːˈ | ɛˈ s | b eːˈ")
        for word in ("IBM", "TV", "KI", "HBO"):
            self.assertIsNotNone(g2p_de._spelled(word, True), word)
        for word in ("ONE", "GO", "SKY", "THE", "BIG", "YOU", "PRO", "MAX", "UHR", "IHR", "NEU", "UND", "TOP",
                     "NATO", "UNO", "ZIB", "AM", "IN", "IV", "DIE", "WIEN"):       # read as a word
            self.assertIsNone(g2p_de._spelled(word, True), word)

    def test_every_reading_has_one_main_stress(self):
        for table in (g2p_de.EXCEPTIONS, g2p_de.ENGLISH, g2p_de.AUSTRIAN):
            for written, phones in table.items():
                self.assertEqual(phones.count("ˈ"), 1, written)


if __name__ == "__main__":
    unittest.main()
