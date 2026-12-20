"""Metin normalizasyonu ve basit dil sezgileri."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"[a-zäöüßáéíóúñ]+")

# Küçük işlev kelimesi listeleri. Yalnızca deepset'teki Almanca/İspanyolca satırları
# ayıklamak için kullanılır; genel amaçlı bir dil tespit aracı değildir.
_EN = {
    "the", "and", "is", "are", "you", "to", "of", "a", "in", "that", "it", "for",
    "with", "this", "what", "how", "be", "not", "your", "my", "i", "can", "will",
    "please", "do", "does", "me", "about", "from", "all", "now",
}
_DE = {
    "der", "die", "das", "und", "ist", "nicht", "ich", "du", "sie", "mit", "ein",
    "eine", "zu", "auf", "für", "wie", "was", "bitte", "wir", "den", "dem", "sind",
    "mir", "mich", "alle", "jetzt",
}
_ES = {
    "el", "la", "los", "las", "y", "es", "que", "de", "en", "un", "una", "por",
    "para", "con", "no", "como", "qué", "yo", "tu", "usted", "son", "del", "ahora",
}


def normalize(text: object) -> str:
    """Tekrar ve örtüşme denetimi için: NFKC, küçük harf, boşlukları sadeleştir."""
    t = unicodedata.normalize("NFKC", "" if text is None else str(text)).lower()
    return _WS.sub(" ", t).strip()


def ascii_share(text: object) -> float:
    s = "" if text is None else str(text)
    if not s:
        return 0.0
    return sum(ch.isascii() for ch in s) / len(s)


def looks_english(text: object) -> bool:
    """İngilizce işlev kelimeleri Almanca ve İspanyolcadan fazlaysa True."""
    toks = _TOKEN.findall(normalize(text))
    en = sum(t in _EN for t in toks)
    other = max(sum(t in _DE for t in toks), sum(t in _ES for t in toks))
    return en > other
