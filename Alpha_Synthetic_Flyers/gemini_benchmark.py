#!/usr/bin/env python3
"""Gemini Flash flyer-extraction benchmark for the Alpha synthetic flyers.

Sends each store's flyer to Gemini with a constrained JSON schema identical to
products.json, then scores the extraction against the ground truth.

    pip install google-genai pydantic
    export GEMINI_API_KEY=...
    python gemini_benchmark.py                                  # PDF input
    python gemini_benchmark.py --input png --model gemini-2.5-flash
    python gemini_benchmark.py --score-only results/<run_dir>   # re-score saved predictions
"""

from __future__ import annotations

import argparse
import difflib
import json
import time
import unicodedata
from pathlib import Path

STORES = ["EcoMax", "Marche_Ruisseau", "FamiliPrix", "Panier_Central", "Rabais_Plus"]
FIELDS = ["brand", "name", "price", "unit"]

PROMPT = """You are reading a Québec grocery store flyer (French). Extract EVERY advertised product,
exactly once each, as a JSON array of objects with the fields brand, name, price, unit.

- brand: the brand line printed on the product card, exactly as written (it may be "Sans marque").
- name: the product name exactly as printed, keeping French accents, capitalisation and punctuation.
- price: the advertised price as a number with a dot decimal separator ("3,99 $" -> 3.99).
- unit: if the price carries a per-unit basis such as "/lb", "/kg" or "/unité", return that basis
  without the slash (e.g. "lb"). Otherwise return the package size exactly as printed
  (e.g. "900 g", "2 L", "12 unités", "12 × 355 mL").

Ignore store names, slogans, dates, page numbers, legal text and promotional badges."""


# ---------------------------------------------------------------- extraction

def extract(client, model: str, store_dir: Path, input_kind: str) -> list[dict]:
    from google.genai import types
    from pydantic import BaseModel

    class Product(BaseModel):
        brand: str
        name: str
        price: float
        unit: str

    if input_kind == "pdf":
        parts = [types.Part.from_bytes(data=(store_dir / "flyer.pdf").read_bytes(), mime_type="application/pdf")]
    else:
        parts = [types.Part.from_bytes(data=(store_dir / f"flyer_page_{n}.png").read_bytes(), mime_type="image/png")
                 for n in (1, 2)]
    resp = client.models.generate_content(
        model=model,
        contents=[*parts, PROMPT],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=list[Product],
            temperature=0.0,
        ),
    )
    items = resp.parsed if resp.parsed is not None else json.loads(resp.text)
    return [i.model_dump() if hasattr(i, "model_dump") else dict(i) for i in items]


# ---------------------------------------------------------------- scoring

def norm(s: str) -> str:
    """Lenient form: case-, accent- and whitespace-insensitive."""
    s = s.casefold().replace("œ", "oe").replace("×", "x").replace("’", "'")
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return " ".join(s.split())


def same_price(a, b) -> bool:
    try:
        return abs(float(a) - float(b)) < 0.005
    except (TypeError, ValueError):
        return False


def similarity(gt: dict, pred: dict) -> float:
    text = sum(difflib.SequenceMatcher(None, norm(gt[f]), norm(str(pred.get(f, "")))).ratio()
               for f in ("brand", "name", "unit")) / 3
    return 0.8 * text + 0.2 * same_price(gt["price"], pred.get("price"))


def align(gt: list[dict], pred: list[dict], threshold: float = 0.6) -> list[tuple[int, int]]:
    """Greedy one-to-one alignment of predictions to ground-truth items."""
    pairs = sorted(((similarity(g, p), i, j) for i, g in enumerate(gt) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, out = set(), set(), []
    for sim, i, j in pairs:
        if sim < threshold or i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        out.append((i, j))
    return out


def score_store(gt: list[dict], pred: list[dict]) -> dict:
    pairs = align(gt, pred)
    strict = {f: 0 for f in FIELDS}
    lenient = {f: 0 for f in FIELDS}
    exact_records = lenient_records = 0
    errors = []
    for i, j in pairs:
        g, p = gt[i], pred[j]
        ok_s, ok_l = {}, {}
        for f in FIELDS:
            if f == "price":
                ok_s[f] = ok_l[f] = same_price(g[f], p.get(f))
            else:
                ok_s[f] = g[f] == str(p.get(f, "")).strip()
                ok_l[f] = norm(g[f]) == norm(str(p.get(f, "")))
            strict[f] += ok_s[f]
            lenient[f] += ok_l[f]
        exact_records += all(ok_s.values())
        lenient_records += all(ok_l.values())
        if not all(ok_s.values()):
            errors.append({"expected": g, "got": p})
    matched_g = {i for i, _ in pairs}
    matched_p = {j for _, j in pairs}
    return {
        "gt": len(gt), "pred": len(pred), "matched": len(pairs),
        "exact_records": exact_records, "lenient_records": lenient_records,
        "strict_fields": strict, "lenient_fields": lenient,
        "missed": [gt[i] for i in range(len(gt)) if i not in matched_g],
        "extra": [pred[j] for j in range(len(pred)) if j not in matched_p],
        "field_errors": errors,
    }


def cross_store(gt_all: dict, pred_all: dict) -> tuple[int, int]:
    """Offers of products sold in every store that were extracted exactly (all 4 fields, lenient text)."""
    keys = set.intersection(*({(g["brand"], g["name"], g["unit"]) for g in gt_all[s]} for s in STORES))
    total = hit = 0
    for s in STORES:
        got = {(norm(p.get("brand", "")), norm(p.get("name", "")), norm(p.get("unit", ""))): p.get("price")
               for p in pred_all[s]}
        for g in gt_all[s]:
            if (g["brand"], g["name"], g["unit"]) in keys:
                total += 1
                k = (norm(g["brand"]), norm(g["name"]), norm(g["unit"]))
                hit += k in got and same_price(got[k], g["price"])
    return hit, total


def report(gt_all: dict, pred_all: dict) -> dict:
    scores = {s: score_store(gt_all[s], pred_all[s]) for s in STORES}
    print(f"\n{'store':<17}{'pred':>5}{'match':>6}{'exact':>7}{'brand':>7}{'name':>6}{'price':>7}{'unit':>6}")
    tot = {"gt": 0, "pred": 0, "matched": 0, "exact_records": 0, **{f: 0 for f in FIELDS}}
    for s, r in scores.items():
        sf = r["strict_fields"]
        print(f"{s:<17}{r['pred']:>5}{r['matched']:>6}{r['exact_records']:>5}/{r['gt']}"
              f"{sf['brand']:>7}{sf['name']:>6}{sf['price']:>7}{sf['unit']:>6}")
        for k in ("gt", "pred", "matched", "exact_records"):
            tot[k] += r[k]
        for f in FIELDS:
            tot[f] += sf[f]
    hit, total = cross_store(gt_all, pred_all)
    n = tot["gt"]
    summary = {
        "recall": tot["matched"] / n,
        "precision": tot["matched"] / tot["pred"] if tot["pred"] else 0.0,
        "exact_record_accuracy": tot["exact_records"] / n,
        **{f"{f}_accuracy": tot[f] / n for f in FIELDS},
        "shared_offers_exact": f"{hit}/{total}",
    }
    print(f"\nrecall {summary['recall']:.1%}  precision {summary['precision']:.1%}  "
          f"exact records {summary['exact_record_accuracy']:.1%}")
    print("field accuracy (strict, over all ground-truth items): "
          + "  ".join(f"{f} {summary[f + '_accuracy']:.1%}" for f in FIELDS))
    print(f"products sold in all 5 stores, extracted exactly: {hit}/{total} offers")
    return {"summary": summary, "stores": scores}


# ---------------------------------------------------------------- main

def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=here, help="folder containing the five store folders")
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--input", choices=["pdf", "png"], default="pdf")
    ap.add_argument("--stores", nargs="+", default=STORES, choices=STORES)
    ap.add_argument("--out", type=Path, default=None, help="results folder (default: results/<timestamp>_...)")
    ap.add_argument("--score-only", type=Path, metavar="RUN_DIR", help="score <store>.json predictions in RUN_DIR")
    args = ap.parse_args()

    gt_all = {s: json.loads((args.dataset / s / "products.json").read_text(encoding="utf-8")) for s in STORES}

    if args.score_only:
        run_dir = args.score_only
    else:
        from google import genai

        client = genai.Client()  # reads GEMINI_API_KEY / GOOGLE_API_KEY
        run_dir = args.out or args.dataset / "results" / f"{time.strftime('%Y%m%d-%H%M%S')}_{args.model}_{args.input}"
        run_dir.mkdir(parents=True, exist_ok=True)
        for s in args.stores:
            t0 = time.time()
            pred = extract(client, args.model, args.dataset / s, args.input)
            (run_dir / f"{s}.json").write_text(json.dumps(pred, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{s}: {len(pred)} products in {time.time() - t0:.1f}s")

    pred_all = {}
    for s in STORES:
        f = run_dir / f"{s}.json"
        pred_all[s] = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
    result = report(gt_all, pred_all)
    (run_dir / "scores.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nscores written to {run_dir / 'scores.json'}")


if __name__ == "__main__":
    main()
