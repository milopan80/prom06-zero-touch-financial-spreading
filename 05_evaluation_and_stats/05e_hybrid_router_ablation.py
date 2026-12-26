import csv, json
from pathlib import Path

ROOT = Path("/mnt/nvme/prom06_final_deliverable")
POS_KEYS = {
    "cost_of_sales", "administrative_expenses", "tangible_assets",
    "creditors_due_within_one_year", "creditors_after_one_year",
    "trade_creditors", "bank_borrowings",
}

def clean(v):
    if v in (None, "", 0, 0.0):
        return None
    try:
        x = float(v)
        return None if x == 0.0 else x
    except Exception:
        return None

def identity_failed(parsed):
    if not isinstance(parsed, list) or len(parsed) != 2:
        return True
    for yr in (0, 1):
        d = parsed[yr] or {}
        rev, cos, gp = clean(d.get("turnover_revenue")), clean(d.get("cost_of_sales")), clean(d.get("gross_profit"))
        if rev is not None and cos is not None and gp is not None:
            if abs((rev - abs(cos)) - gp) > 2.0:
                return True
        na, sf = clean(d.get("net_assets_liabilities")), clean(d.get("shareholders_funds"))
        if na is not None and sf is not None:
            if abs(na - sf) > 2.0:
                return True
    return False

def load_preds(path):
    return {json.loads(l)["doc_id"]: json.loads(l).get("parsed_output") for l in open(path)}

def load_tel(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            out[r["doc_id"]] = r
    return out

def evaluate_policy(name, route_fn, gt, local_p, cloud_p, local_t, cloud_t):
    tp = fp = fn = 0
    escalated = 0
    total_cost = 0.0
    total_lat = 0.0
    for d, g in gt.items():
        esc = route_fn(d)
        if esc:
            escalated += 1
            p = cloud_p.get(d)
            total_cost += float(cloud_t[d].get("cost_usd") or 0.0)
            # Pre-routed (Cloud Only or chunks>1) incurs cloud latency only; identity-fail pays local + cloud
            pre_routed = ("Cloud Only" in name) or ("Multi-Chunk Only" in name) or (
                "OR Multi-Chunk" in name and int(float(local_t[d].get("chunks") or local_t[d].get("num_chunks") or 1)) > 1
            )
            if pre_routed:
                total_lat += float(cloud_t[d].get("inference_sec") or 0.0)
            else:
                total_lat += float(local_t[d].get("inference_sec") or 0.0) + float(cloud_t[d].get("inference_sec") or 0.0)
        else:
            p = local_p.get(d)
            total_lat += float(local_t[d].get("inference_sec") or 0.0)

        if not isinstance(p, list) or len(p) != 2:
            for yr in (0, 1):
                fn += sum(1 for k, v in g[yr].items() if k != "period_type" and clean(v) is not None)
            continue
        for yr in (0, 1):
            for k in g[yr]:
                if k == "period_type":
                    continue
                gv, pv = clean(g[yr].get(k)), clean(p[yr].get(k))
                if gv is None and pv is None:
                    continue
                if gv is None and pv is not None:
                    fp += 1
                elif gv is not None and pv is None:
                    fn += 1
                else:
                    g_cmp, p_cmp = (abs(gv), abs(pv)) if k in POS_KEYS else (gv, pv)
                    if abs(g_cmp - p_cmp) <= 2.0:
                        tp += 1
                    else:
                        fp += 1
                        fn += 1
    prec = 100 * tp / (tp + fp) if (tp + fp) else 0.0
    rec = 100 * tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "policy": name,
        "local_resolved_pct": 100.0 - escalated,
        "cloud_escalated_pct": float(escalated),
        "precision_pct": round(prec, 2),
        "recall_pct": round(rec, 2),
        "f1_micro_pct": round(f1, 2),
        "mean_latency_s": round(total_lat / len(gt), 2),
        "cost_per_1k_usd": round(total_cost * 10.0, 2),
    }

def main():
    gt = json.load(open(ROOT / "data_manifests/holdout_ground_truth.json"))
    local_p = load_preds(ROOT / "outputs/raw_predictions/preds_base_zeroshot_holdout100.jsonl")
    cloud_p = load_preds(ROOT / "outputs/raw_predictions/preds_gemini_flash_holdout100.jsonl")
    local_t = load_tel(ROOT / "outputs/telemetry_logs/telemetry_base_zeroshot_holdout100.csv")
    cloud_t = load_tel(ROOT / "outputs/telemetry_logs/telemetry_gemini_flash_holdout100.csv")

    chunks = {d: int(float(local_t[d].get("chunks") or local_t[d].get("num_chunks") or 1)) for d in gt}
    id_fail = {d: identity_failed(local_p.get(d)) for d in gt}

    policies = [
        ("Local Only (base_zeroshot)", lambda d: False),
        ("Hybrid: Identity-Fail Gate", lambda d: id_fail[d]),
        ("Hybrid: Multi-Chunk Only (chunks>1)", lambda d: chunks[d] > 1),
        ("Hybrid: Identity-Fail OR Multi-Chunk", lambda d: id_fail[d] or chunks[d] > 1),
        ("Cloud Only (gemini_flash)", lambda d: True),
    ]

    rows = [evaluate_policy(n, fn, gt, local_p, cloud_p, local_t, cloud_t) for n, fn in policies]
    out_dir = ROOT / "outputs/summary_tables"
    with open(out_dir / "hybrid_router_pareto_holdout100.json", "w") as f:
        json.dump(rows, f, indent=2)
    with open(out_dir / "hybrid_router_pareto_holdout100.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"{'POLICY':<38} | {'LOCAL%':>6} | {'CLOUD%':>6} | {'F1%':>6} | {'LAT(s)':>6} | {'$/1k':>6}")
    print("-" * 82)
    for r in rows:
        print(f"{r['policy']:<38} | {r['local_resolved_pct']:>5.1f}% | {r['cloud_escalated_pct']:>5.1f}% | {r['f1_micro_pct']:>5.2f}% | {r['mean_latency_s']:>6.2f} | ${r['cost_per_1k_usd']:>5.2f}")

if __name__ == "__main__":
    main()
