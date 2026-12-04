"""Hand-written readings of services/tinyvoca/g2p_de.py (exceptions-de.json, english-de.json, austrian-de.json).
They are looked up before the letter-to-sound model, so this runs without apptor-g2p-de.onnx.

    PYTHONPATH=services python -m unittest discover -s tests
"""
import json
import unittest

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

    def test_dictionaries(self):
        plain, austrian, fallback = g2p_de._dictionaries()
        self.assertEqual((len(plain), len(austrian), len(fallback)), (0, 12433, 98184))
        # Leo: only with the Austrian accent, as written or capitalised; s is voiceless there
        self.assertEqual(austrian["abendessen"], "ɑːˈ b ə n t ɛ s ə n")
        self.assertEqual(said("Abendessen", austrian=True), "ɑːˈ b ə n t ɛ s ə n")
        self.assertEqual(said("abendessen", austrian=True), "ɑːˈ b ə n t ɛ s ə n")
        # the hand-written lists win over Leo: Melange, and austrian-de.json's Donnerstag
        self.assertNotEqual(austrian["melange"], "m eː l ɔˈ ŋ ʃ")
        self.assertEqual(said("Melange", austrian=True), "m eː l ɔˈ ŋ ʃ")
        self.assertEqual(said("Donnerstag", austrian=True), "d ɔˈ n ɐ s d ɑː k")
        # CMUdict: any case, both accents
        for written in ("Firefox", "firefox", "FIREFOX"):
            self.assertEqual(said(written), fallback["firefox"])
        self.assertEqual(said("Dropbox", austrian=True), fallback["dropbox"])
        self.assertEqual(said("WordPress"), "v œˈ ɐ t p r ɛ s")          # english-de.json wins over CMUdict

    def test_dictionaries_off(self):
        saved = g2p_de._state.pop("dictionaries", None), g2p_de.DICTIONARIES
        try:
            g2p_de.DICTIONARIES = "none"
            self.assertEqual(g2p_de._dictionaries(), ({}, {}, {}))
            g2p_de._state.pop("dictionaries")
            g2p_de.DICTIONARIES = str(g2p_de.HERE / "leo-at.json")
            plain, austrian, fallback = g2p_de._dictionaries()
            self.assertEqual((len(plain), len(austrian), len(fallback)), (0, 12433, 0))
        finally:
            g2p_de._state.pop("dictionaries", None)
            g2p_de.DICTIONARIES = saved[1]
            if saved[0] is not None:
                g2p_de._state["dictionaries"] = saved[0]

    def test_every_reading_has_one_main_stress(self):
        for table in (g2p_de.EXCEPTIONS, g2p_de.ENGLISH, g2p_de.AUSTRIAN):
            for written, phones in table.items():
                self.assertEqual(phones.count("ˈ"), 1, written)


if __name__ == "__main__":
    unittest.main()
