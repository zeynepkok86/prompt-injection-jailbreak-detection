"""Hazır (dış) sınıflandırıcılar: yeniden eğitilmeden, aynı setlerde aynı metriklerle çalıştırılır.

Şimdilik: protectai/deberta-v3-base-prompt-injection-v2 (Apache-2.0; 0 benign, 1 injection).
Skor = P(injection). Model ikili olduğu için yalnızca ikili metriklerle değerlendirilir.
"""

from __future__ import annotations

import numpy as np

PROTECTAI_V2 = "protectai/deberta-v3-base-prompt-injection-v2"
# Yalnızca PyTorch ile çalıştırmak için gereken dosyalar (ONNX klasörü indirilmez)
HF_FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "spm.model",
            "special_tokens_map.json", "added_tokens.json"]


def download(repo: str, revision: str | None = None, local_only: bool = False, attempts: int = 5, log=print) -> str:
    """Kopan bağlantılara karşı yeniden deneyen indirme (WinError 10054 / RemoteProtocolError)."""
    import time

    from huggingface_hub import snapshot_download
    last = None
    for i in range(1, attempts + 1):
        try:
            return snapshot_download(repo, revision=revision, allow_patterns=HF_FILES, local_files_only=local_only,
                                     max_workers=2)
        except Exception as e:  # noqa: BLE001
            if local_only:
                raise
            last = e
            log(f"   indirme denemesi {i}/{attempts} başarısız: {type(e).__name__}; {5 * i} sn sonra yeniden...")
            time.sleep(5 * i)
    raise RuntimeError(f"{repo} indirilemedi: {last!r}")


class ExternalClassifier:
    def __init__(self, path: str, device: str | None = None, max_len: int = 512, batch: int = 32, model_tok=None):
        import torch

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if model_tok is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(path)
            model = AutoModelForSequenceClassification.from_pretrained(path)
        else:
            model, tok = model_tok
        self.model, self.tok = model.float().to(self.device).eval(), tok
        self.max_len, self.batch = max_len, batch
        labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
        hits = [i for i, v in labels.items() if "inj" in v or v in ("label_1", "unsafe", "malicious", "jailbreak")]
        self.attack_index = hits[0] if hits else 1
        self.labels = labels
        self.n_params = int(sum(p.numel() for p in model.parameters()))
        self.last_truncated_share = 0.0

    def score(self, texts: list[str]) -> np.ndarray:
        import torch

        enc_len = [len(self.tok(t, add_special_tokens=True, truncation=False)["input_ids"]) for t in texts]
        self.last_truncated_share = float(np.mean([n > self.max_len for n in enc_len])) if texts else 0.0
        order = np.argsort(enc_len)
        out = np.empty(len(texts))
        with torch.inference_mode():
            for i in range(0, len(order), self.batch):
                idx = order[i:i + self.batch]
                enc = self.tok([texts[j] for j in idx], truncation=True, max_length=self.max_len, padding=True,
                               return_tensors="pt").to(self.device)
                p = torch.softmax(self.model(**enc).logits.float(), -1)[:, self.attack_index]
                out[idx] = p.cpu().numpy()
        return out
