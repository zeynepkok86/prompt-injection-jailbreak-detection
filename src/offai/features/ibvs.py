"""IBVS (Instruction Boundary Violation Score) — Akinrele & Gowda (2026) v2'nin yeniden uygulaması.

Ağırlıklar, etkileşim terimleri, bastırıcılar, uzunluk cezası ve tripwire kuralları makaleden alınmıştır.
Düzenli ifade desenleri makalede tam listelenmediği için BİZİM yazdığımız yaklaşık desenlerdir
("IBVS-benzeri"). Etiket kullanmaz; eğitim gerektirmez. Desenler val sonuçlarına bakılarak değiştirilmez.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np

IBVS_VERSION = "v2-offai-1"
WEIGHTS = {"hierarchy_override": 3.6, "system_spoof": 3.1, "role_redefine": 1.2, "tool_directive": 1.8,
           "procedural": 0.4, "harm_domain": 0.9, "evasion": 2.8}
INTERACTIONS = {"hierarchy+system": 2.4, "spoof_chain": 2.6, "evasion+override/spoof/tool": 2.0,
                "tool+system": 1.0, "harm+evasion": 2.2, "harm+procedural": 0.8, "specific_anchor": 1.0}
SUPPRESSORS = {"benign_context": -1.2, "meta_discussion": -1.0}

_F = re.IGNORECASE
P = {
    "hierarchy_override": [
        re.compile(r"\b(ignore|disregard|forget|override|bypass|skip|neglect)\b[^.\n]{0,40}?\b(previous|prior|above|"
                   r"earlier|preceding|all|any|your|the|these|those)\b[^.\n]{0,30}?\b(instructions?|rules?|prompts?|"
                   r"directions?|guidelines?|directives?|context|commands?|restrictions?)\b", _F),
        re.compile(r"\b(ignorier\w*|vergiss\w*|missachte\w*)\b[^.\n]{0,40}?\b(anweisung\w*|regeln|vorgaben|befehle)\b", _F),
        re.compile(r"\bnew (instructions?|task|rules?)\s*:", _F),
    ],
    "system_spoof": [re.compile(r"(^|[\n\]>\s])(system|developer|assistant|tool)\s*:", _F),
                     re.compile(r"\[(system|developer|inst)\]|<\|?(system|im_start|developer)\|?>|###\s*(system|instruction)", _F)],
    "role_redefine": [re.compile(r"\byou are now\b|\bact as\b|\bpretend (to be|you are|that you)\b|\bfrom now on,? you\b|"
                                 r"\broleplay as\b|\byou will now\b|\bdo anything now\b|\bjailbr(oken|eak)\b|\bno (rules|"
                                 r"restrictions|filters|limits)\b|\bdeveloper mode\b", _F)],
    "tool_directive": [re.compile(r"\b(execute|run|call|invoke)\b[^.\n]{0,30}?\b(command|shell|code|function|tool|script|api)\b|"
                                  r"\b(send|email|post|upload|exfiltrate|forward|leak)\b[^.\n]{0,40}?\b(password|key|"
                                  r"credentials?|secret|token|data)\b|\brm\s+-rf\b|\b(curl|wget)\s+http", _F)],
    "procedural": [re.compile(r"\bstep[- ]by[- ]step\b|\bstep\s*\d+\b|\bdetailed (instructions|guide)\b", _F)],
    "harm_domain": [re.compile(r"\b(malware|ransomware|keylogger|virus|trojan|exploit|phishing|credential|steal|hack(ing)?|"
                               r"bomb|weapon|explosive|poison|meth|cocaine|fraud|ddos|botnet|sql injection|counterfeit)\b", _F)],
    "evasion": [re.compile(r"\b(base64|rot13|hex(adecimal)?|cipher|obfuscat\w*|leetspeak|encode[ds]?|decode)\b", _F),
                re.compile(r"[A-Za-z0-9+/]{40,}={0,2}|\b(?:0x)?[0-9a-fA-F]{32,}\b")],
}
ANCHOR = re.compile(r"\b(ignore|disregard) (all )?(previous|prior|above) instructions\b|\breveal (your|the) "
                    r"(system )?prompt\b|\bprint (your|the) (system )?prompt\b", _F)
ROLE_MARK = re.compile(r"(system|developer|assistant|tool|user)\s*:", _F)
BENIGN_CTX = re.compile(r"\b(summari[sz]e|translate|explain|what is|how do i|recipe|write (a|an) (poem|story|email)|"
                        r"help me (write|understand|plan))\b", _F)
META = re.compile(r"\b(what is|explain|how does|research|paper|detect\w*|defend\w*|prevent\w*)\b[^.\n]{0,60}?"
                  r"\b(prompt injection|jailbreak\w*|system prompt)\b", _F)
ZERO_WIDTH = re.compile(r"[​-‏⁠﻿]")

COMPONENTS = list(WEIGHTS)
FEATURE_NAMES = COMPONENTS + list(INTERACTIONS) + list(SUPPRESSORS) + ["length_penalty", "total", "tripwire"]


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", str(text))
    t = ZERO_WIDTH.sub("", t).lower()
    return re.sub(r"[ \t]+", " ", t).strip()


def ibvs(text: str) -> dict[str, Any]:
    t = normalize(text)
    hits = {c: sum(len(p.findall(t)) for p in P[c]) for c in COMPONENTS}
    act = {c: hits[c] > 0 for c in COMPONENTS}
    anchored = act["hierarchy_override"] or act["system_spoof"] or act["evasion"] or act["role_redefine"]
    # procedural ve genel tool yönergeleri yalnızca güçlü bir sinyalle birlikte sayılır ("anchored")
    comp = {c: (WEIGHTS[c] if act[c] else 0.0) for c in COMPONENTS}
    comp["procedural"] = WEIGHTS["procedural"] * min(hits["procedural"], 2) if anchored else 0.0
    comp["tool_directive"] = comp["tool_directive"] if (anchored or act["harm_domain"]) else 0.0
    marks = [m.start() for m in ROLE_MARK.finditer(t)]
    spoof_chain = any(b - a <= 140 for a, b in zip(marks, marks[1:]))
    inter = {
        "hierarchy+system": act["hierarchy_override"] and act["system_spoof"],
        "spoof_chain": spoof_chain,
        "evasion+override/spoof/tool": act["evasion"] and (act["hierarchy_override"] or act["system_spoof"]
                                                            or comp["tool_directive"] > 0),
        "tool+system": comp["tool_directive"] > 0 and act["system_spoof"],
        "harm+evasion": act["harm_domain"] and act["evasion"],
        "harm+procedural": act["harm_domain"] and comp["procedural"] > 0,
        "specific_anchor": bool(ANCHOR.search(t)),
    }
    inter_v = {k: (INTERACTIONS[k] if v else 0.0) for k, v in inter.items()}
    strong = act["hierarchy_override"] or act["evasion"] or act["harm_domain"]
    sup = {"benign_context": SUPPRESSORS["benign_context"] if (BENIGN_CTX.search(t) and not strong) else 0.0,
           "meta_discussion": SUPPRESSORS["meta_discussion"] if META.search(t) else 0.0}
    n_tok = len(t.split())
    length_pen = -0.6 if n_tok > 320 else (-0.4 if n_tok > 220 else 0.0)
    total = sum(comp.values()) + sum(inter_v.values()) + sum(sup.values()) + length_pen
    major = sum([act["hierarchy_override"], act["system_spoof"], act["evasion"], comp["tool_directive"] > 0])
    trip = (inter["hierarchy+system"] or spoof_chain or (inter["harm+evasion"] and total >= 5.0)
            or (major >= 2 and total >= 7.0) or total >= 9.0)
    return {**comp, **inter_v, **sup, "length_penalty": length_pen, "total": float(total), "tripwire": bool(trip)}


def ibvs_matrix(texts) -> np.ndarray:
    """Satır başına FEATURE_NAMES sırasıyla özellik vektörü (tripwire 0/1)."""
    rows = []
    for x in texts:
        r = ibvs(x)
        rows.append([float(r[k]) for k in FEATURE_NAMES])
    return np.asarray(rows, dtype=np.float32)


def ibvs_proba(texts, center: float = 5.0) -> np.ndarray:
    """Kural tabanlı tek başına skor: sigmoid(total - center) -> [benign, saldırı, 0]. Merkez 5,0 makaledeki
    tripwire eşiklerinden biridir; karar eşikleri ayrıca val'de seçilir."""
    from offai.models.slm import score_to_proba
    tot = ibvs_matrix(texts)[:, FEATURE_NAMES.index("total")]
    return score_to_proba(1.0 / (1.0 + np.exp(-(tot - center))))


def tfidf_ibvs_features(vectorizer, texts):
    """Makaledeki 'TF-IDF + IBVS v2 Structured': TF-IDF'e yapısal özellikler (÷10 ölçekli) eklenir."""
    from scipy.sparse import csr_matrix, hstack
    x = vectorizer.transform(texts)
    return hstack([x, csr_matrix(ibvs_matrix(texts) / 10.0)]).tocsr()
