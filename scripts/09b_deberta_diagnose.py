"""DeBERTa-v3 NaN tanısı: aynı batch üzerinde tek bir ileri-geri geçişi farklı koşullarda dener.

Her koşul modelin temiz bir kopyasıyla başlar. Raporlanan:
  ileri geçiş kaybı, gizli katman çıktılarında sonlu olmayan değer var mı (hangi katmandan itibaren),
  sonlu olmayan gradyanı olan parametre sayısı ve ilk birkaç adı.

Kullanım:  python scripts/09b_deberta_diagnose.py
Çıktı:     results/dl/deberta_diagnose.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import logging  # noqa: E402

# transformers 5 eğitim modunda "kernels" paketinin tekrar eden uyarılarını gizle (eğitimi etkilemiyor)
logging.getLogger("kernels").setLevel(logging.ERROR)

from offai import config  # noqa: E402
from offai.data.io import load_split  # noqa: E402

NAME = "microsoft/deberta-v3-small"


def main() -> None:
    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print(f"torch {torch.__version__} | transformers {transformers.__version__} | CUDA {torch.cuda.is_available()}")
    tok = AutoTokenizer.from_pretrained(NAME)
    base = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=len(config.labels()))
    print("Kayıtlı parametre veri tipi:", sorted({str(p.dtype) for p in base.parameters()}))
    import os
    if os.environ.get("KEEP_DTYPE") != "1":
        base = base.float()
        print("-> torch.float32'ye çevrildi (eski davranış için: $env:KEEP_DTYPE='1')")
    initial = {k: v.detach().cpu().clone() for k, v in base.state_dict().items()}

    train = load_split("train").sample(16, random_state=42)
    texts, labels = train["text"].tolist(), torch.tensor(train["label"].to_numpy())
    enc_pad = tok(texts[:8], truncation=True, max_length=256, padding=True, return_tensors="pt")
    enc_one = tok(texts[:1], truncation=True, max_length=256, return_tensors="pt")
    enc_max = tok(texts[:8], truncation=True, max_length=256, padding="max_length", return_tensors="pt")
    print(f"Batch: {enc_pad['input_ids'].shape} | anahtarlar: {list(enc_pad.keys())}")

    def attempt(label, device, enc, y, tf32=True, drop_token_type=False, attn=None, dtype=None):
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = tf32
        if attn:
            try:
                model = AutoModelForSequenceClassification.from_pretrained(
                    NAME, num_labels=len(config.labels()), attn_implementation=attn)
            except Exception as e:
                return {"case": label, "error": f"{type(e).__name__}: {str(e)[:120]}"}
        else:
            model = base
        model.load_state_dict(initial)
        model.to(device).train()
        model.zero_grad(set_to_none=True)
        inputs = {k: v.to(device) for k, v in enc.items() if not (drop_token_type and k == "token_type_ids")}
        y = y.to(device)
        try:
            if dtype is not None:
                with torch.autocast(device, dtype=dtype):
                    out = model(**inputs, labels=y, output_hidden_states=True)
            else:
                out = model(**inputs, labels=y, output_hidden_states=True)
            bad_layers = [i for i, h in enumerate(out.hidden_states) if not torch.isfinite(h).all()]
            out.loss.backward()
            bad = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
            gnorm = float(torch.sqrt(sum((p.grad.float() ** 2).sum() for p in model.parameters()
                                         if p.grad is not None and torch.isfinite(p.grad).all())))
            # Duman testindeki gibi: kırp + AdamW adımı, sonra ikinci ileri geçiş
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
            opt.step()
            bad_w = [n for n, p in model.named_parameters() if not torch.isfinite(p).all()]
            with torch.no_grad():
                if dtype is not None:
                    with torch.autocast(device, dtype=dtype):
                        loss2 = model(**inputs, labels=y).loss
                else:
                    loss2 = model(**inputs, labels=y).loss
            r = {"case": label, "loss": float(out.loss.detach()), "nonfinite_hidden_layers": bad_layers,
                 "nonfinite_grad_params": len(bad), "first_bad": bad[:4], "finite_grad_norm": round(gnorm, 3),
                 "nonfinite_weights_after_step": len(bad_w), "first_bad_weights": bad_w[:4],
                 "loss_after_step": float(loss2)}
        except Exception as e:
            r = {"case": label, "error": f"{type(e).__name__}: {str(e)[:160]}"}
        model.to("cpu")
        if device == "cuda":
            torch.cuda.empty_cache()
        return r

    cases = [("CPU fp32, doldurmalı batch", "cpu", enc_pad, labels[:8], {}),
             ("CPU fp32, 256'ya SABİT doldurma", "cpu", enc_max, labels[:8], {})]
    if torch.cuda.is_available():
        cases += [
            ("GPU fp32 + TF32, doldurmalı", "cuda", enc_pad, labels[:8], {"tf32": True}),
            ("GPU fp32 + TF32, 256'ya SABİT doldurma", "cuda", enc_max, labels[:8], {}),
            ("GPU fp32, TF32 KAPALI, 256'ya SABİT doldurma", "cuda", enc_max, labels[:8], {"tf32": False}),
            ("GPU fp32, TF32 KAPALI, doldurmalı", "cuda", enc_pad, labels[:8], {"tf32": False}),
            ("GPU fp32 + TF32, token_type_ids YOK", "cuda", enc_pad, labels[:8], {"drop_token_type": True}),
            ("GPU fp32 + TF32, tek örnek (doldurma yok)", "cuda", enc_one, labels[:1], {}),
            ("GPU bf16 autocast, doldurmalı", "cuda", enc_pad, labels[:8], {"dtype": torch.bfloat16}),
        ]
    results = []
    for label, dev, enc, y, kw in cases:
        r = attempt(label, dev, enc, y, **kw)
        results.append(r)
        if "error" in r:
            print(f"- {label}: HATA {r['error']}")
        else:
            import math
            ok = (r["nonfinite_grad_params"] == 0 and not r["nonfinite_hidden_layers"]
                  and r["nonfinite_weights_after_step"] == 0 and math.isfinite(r["loss_after_step"]))
            print(f"- {label}: kayıp {r['loss']:.3f} | NaN gradyanlı parametre {r['nonfinite_grad_params']} "
                  f"{r['first_bad']} | adım sonrası NaN ağırlık {r['nonfinite_weights_after_step']} "
                  f"{r['first_bad_weights']} | adım sonrası kayıp {r['loss_after_step']:.3f} -> "
                  f"{'TEMİZ' if ok else 'SORUNLU'}")

    out = config.RESULTS / "dl" / "deberta_diagnose.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__,
                               "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nKaydedildi: {out}")


if __name__ == "__main__":
    main()
