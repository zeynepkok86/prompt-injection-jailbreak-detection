import json

import pandas as pd
import pytest

from offai.data.audit import run_audit, summarize_annotation


@pytest.fixture()
def audited(raw_dir, tmp_path):
    rep = tmp_path / "results" / "audit.json"
    ann = tmp_path / "interim" / "annotation.csv"
    r = run_audit(raw_dir, rep, ann, n_per_class=5, seed=42)
    return r, rep, ann


def test_report_written_and_counts(audited):
    r, rep, _ = audited
    assert json.loads(rep.read_text(encoding="utf-8"))["seed"] == 42
    s = r["safety"]["split_stats"]["train"]
    assert s["n"] == 66
    assert s["by_label"] == {"benign": 23, "injection": 22, "harmful_request": 21}


def test_conflicts_overlap_and_cross_variant(audited):
    r, _, _ = audited
    assert r["safety"]["duplicates_conflicts"]["train"]["conflict_texts"] == 1
    assert r["safety"]["train_test_overlap"]["test_rows_also_in_train"] == 1
    assert r["safety"]["ood_overlap"]["itw"]["rows_in_jv_train"] == 1
    c = r["cross_variant"]
    assert c["shared_texts"] == 15
    # safety'deki zararlı istekler binary'de "attack" (1) olarak geçiyor
    harmful = c["label_crosstab_safety_rows_x_binary_cols"]["harmful_request"]
    assert harmful["attack"] == 5 and harmful.get("benign", 0) == 0


def test_annotation_sample_per_class(audited):
    _, _, ann = audited
    df = pd.read_csv(ann, encoding="utf-8-sig")
    counts = df.groupby(["variant", "given_label"]).size().to_dict()
    assert counts[("safety", "harmful_request")] == 5
    assert counts[("binary", "attack")] == 5
    assert df["uygun_mu"].isna().all()


def _fill(ann, tmp_path, n_per_class, yes_for, m_for=None):
    m_for = m_for or {}
    df = pd.read_csv(ann, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rows = []
    for lab in ("benign", "injection", "harmful_request"):
        for i in range(n_per_class):
            rows.append({"sample_id": f"s{lab}{i}", "variant": "safety", "given_label": lab, "text": "x",
                         "uygun_mu": ("M" if i < m_for.get(lab, 0) else "E") if i < yes_for.get(lab, n_per_class) else "H",
                         "gercek_sinif": "", "not": ""})
    out = tmp_path / "filled.csv"
    pd.concat([df, pd.DataFrame(rows)]).query("variant == 'safety' and text == 'x'").to_csv(
        out, index=False, encoding="utf-8-sig")
    return out


def test_decision_safety_when_all_classes_fit(audited, tmp_path):
    out = _fill(audited[2], tmp_path, 50, {})
    assert summarize_annotation(out)["decision"] == "safety"


def test_decision_binary_when_a_class_fails(audited, tmp_path):
    out = _fill(audited[2], tmp_path, 50, {"harmful_request": 30})
    s = summarize_annotation(out)
    assert s["decision"] == "binary"
    assert s["per_class"]["safety"]["harmful_request"]["agreement"] == 0.6


def test_decision_incomplete_when_too_few(audited, tmp_path):
    out = _fill(audited[2], tmp_path, 20, {})
    assert summarize_annotation(out)["decision"].startswith("EKSIK")


@pytest.mark.parametrize("sep,encoding", [(";", "utf-8-sig"), (";", "cp1254"), (",", "cp1254")])
def test_reads_excel_turkish_csv_variants(audited, tmp_path, sep, encoding):
    out = _fill(audited[2], tmp_path, 50, {})
    df = pd.read_csv(out, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df.loc[0, "not"] = "şüpheli, ğ ı ö"  # Türkçe karakter + ayırıcı içeren metin
    excel = tmp_path / f"excel_{encoding}.csv"
    df.to_csv(excel, index=False, sep=sep, encoding=encoding)
    assert summarize_annotation(excel)["decision"] == "safety"


def test_manipulation_counts_as_fit_but_flagged_in_strict(audited, tmp_path):
    out = _fill(audited[2], tmp_path, 50, {"injection": 42}, m_for={"injection": 8})
    s = summarize_annotation(out)
    inj = s["per_class"]["safety"]["injection"]
    assert (inj["E"], inj["M"], inj["H"]) == (34, 8, 8)
    assert inj["agreement"] == 0.84 and inj["agreement_strict"] == 0.68
    assert s["decision"] == "safety"
    assert s["strict_also_passes"] is False
