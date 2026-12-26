import { NextRequest, NextResponse } from "next/server";
import fs from "node:fs";
import path from "node:path";

const RESEARCH_ROOT = "/mnt/nvme/prom06_final_deliverable";
const MD_DIR = "/mnt/nvme/ch_archive/Research_Project/final_holdout_100/markdown";

type PeriodRow = Record<string, number | string | null>;

function readJsonlDoc(filePath: string, docId: string): PeriodRow[] | null {
  if (!fs.existsSync(filePath)) return null;
  const lines = fs.readFileSync(filePath, "utf-8").split("\n");
  for (const line of lines) {
    if (!line.trim()) continue;
    if (line.includes(`"${docId}"`)) {
      try {
        const obj = JSON.parse(line);
        if (obj.doc_id === docId) return obj.parsed_output ?? null;
      } catch {
        continue;
      }
    }
  }
  return null;
}

function cleanNum(v: unknown): number | null {
  if (v === null || v === undefined || v === "" || v === 0 || v === 0.0) return null;
  const n = Number(v);
  return Number.isFinite(n) && n !== 0 ? n : null;
}

function checkIdentities(parsed: PeriodRow[] | null) {
  if (!Array.isArray(parsed) || parsed.length !== 2) {
    return { gpPass: null as boolean | null, bsPass: null as boolean | null };
  }
  let gpChecked = false;
  let gpPass = true;
  let bsChecked = false;
  let bsPass = true;

  for (const yr of [0, 1]) {
    const d = parsed[yr] || {};
    const rev = cleanNum(d.turnover_revenue);
    const cos = cleanNum(d.cost_of_sales);
    const gp = cleanNum(d.gross_profit);
    if (rev !== null && cos !== null && gp !== null) {
      gpChecked = true;
      if (Math.abs(rev - Math.abs(cos) - gp) > 2.0) gpPass = false;
    }
    const na = cleanNum(d.net_assets_liabilities);
    const sf = cleanNum(d.shareholders_funds);
    if (na !== null && sf !== null) {
      bsChecked = true;
      if (Math.abs(na - sf) > 2.0) bsPass = false;
    }
  }
  return {
    gpPass: gpChecked ? gpPass : null,
    bsPass: bsChecked ? bsPass : null,
  };
}

export async function GET(req: NextRequest) {
  const docId = req.nextUrl.searchParams.get("id")?.trim() || "";
  const exportFmt = req.nextUrl.searchParams.get("export")?.trim() || "";
  const arm = req.nextUrl.searchParams.get("arm")?.trim() || "gemini_flash";

  if (!/^[A-Za-z0-9_]+$/.test(docId)) {
    return NextResponse.json({ error: "Invalid doc_id" }, { status: 400 });
  }

  const gtPath = path.join(RESEARCH_ROOT, "data_manifests/holdout_ground_truth.json");
  const gtAll = JSON.parse(fs.readFileSync(gtPath, "utf-8")) as Record<string, PeriodRow[]>;
  const groundTruth = gtAll[docId];
  if (!groundTruth) {
    return NextResponse.json({ error: "Document not found in frozen cohort" }, { status: 404 });
  }

  const predDir = path.join(RESEARCH_ROOT, "outputs/raw_predictions");
  const basePred = readJsonlDoc(path.join(predDir, "preds_base_zeroshot_holdout100.jsonl"), docId);
  const qloraPred = readJsonlDoc(path.join(predDir, "preds_qlora_v2_holdout100.jsonl"), docId);
  const geminiPred = readJsonlDoc(path.join(predDir, "preds_gemini_flash_holdout100.jsonl"), docId);

  if (exportFmt === "csv" || exportFmt === "json") {
    const selected =
      arm === "base_zeroshot" ? basePred : arm === "qlora_v2" ? qloraPred : geminiPred;
    const keys = Object.keys(groundTruth[0] || {}).filter((k) => k !== "period_type");

    if (exportFmt === "json") {
      return new NextResponse(
        JSON.stringify({ doc_id: docId, arm, periods: selected }, null, 2),
        {
          headers: {
            "Content-Type": "application/json",
            "Content-Disposition": `attachment; filename="${docId}_${arm}_3statement.json"`,
          },
        }
      );
    }

    const csvLines = ["frs102_key,current_year_gbp,prior_year_gbp,ground_truth_cy,ground_truth_py"];
    for (const k of keys) {
      const pCy = selected?.[0]?.[k] ?? "";
      const pPy = selected?.[1]?.[k] ?? "";
      const gCy = groundTruth?.[0]?.[k] ?? "";
      const gPy = groundTruth?.[1]?.[k] ?? "";
      csvLines.push(`${k},${pCy},${pPy},${gCy},${gPy}`);
    }
    return new NextResponse(csvLines.join("\n"), {
      headers: {
        "Content-Type": "text/csv; charset=utf-8",
        "Content-Disposition": `attachment; filename="${docId}_${arm}_3statement.csv"`,
      },
    });
  }

  const mdPath = path.join(MD_DIR, `${docId}.md`);
  const markdown = fs.existsSync(mdPath)
    ? fs.readFileSync(mdPath, "utf-8").slice(0, 40000)
    : "Markdown file not found.";

  return NextResponse.json({
    doc_id: docId,
    markdown,
    ground_truth: groundTruth,
    predictions: {
      base_zeroshot: basePred,
      qlora_v2: qloraPred,
      gemini_flash: geminiPred,
    },
    identities: {
      base_zeroshot: checkIdentities(basePred),
      qlora_v2: checkIdentities(qloraPred),
      gemini_flash: checkIdentities(geminiPred),
    },
  });
}
