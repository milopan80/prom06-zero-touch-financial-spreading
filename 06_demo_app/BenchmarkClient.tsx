"use client";

import React, { useEffect, useState } from "react";
import {
  Activity,
  CheckCircle2,
  Cpu,
  Download,
  FileText,
  GitBranch,
  Scale,
  XCircle,
} from "lucide-react";

export interface ArmSummary {
  arm: string;
  doc_micro_pct: number;
  precision_pct: number;
  recall_pct: number;
  f1_micro_pct: number;
  composite_l02_pct: number;
  key_f1_micro_pct: number;
  gp_identity_pct: number;
  bs_identity_pct: number;
  mean_inference_sec: number;
  peak_vram_gb: number | null;
  cost_per_1000_usd: number;
}

export interface ParetoRow {
  policy: string;
  local_resolved_pct: number;
  cloud_escalated_pct: number;
  f1_micro_pct: number;
  mean_latency_s: number;
  cost_per_1k_usd: number;
}

export interface StatTestRow {
  comparison: string;
  mean_diff_pp: number;
  ci95_lo_pp: number;
  ci95_hi_pp: number;
  wilcoxon_p: number;
  cohens_d: number;
  wins_a: number;
  wins_b: number;
  ties: number;
}

type PeriodRow = Record<string, number | string | null>;

interface DocAuditPayload {
  doc_id: string;
  markdown: string;
  ground_truth: PeriodRow[];
  predictions: {
    base_zeroshot: PeriodRow[] | null;
    qlora_v2: PeriodRow[] | null;
    gemini_flash: PeriodRow[] | null;
  };
  identities: {
    base_zeroshot: { gpPass: boolean | null; bsPass: boolean | null };
    qlora_v2: { gpPass: boolean | null; bsPass: boolean | null };
    gemini_flash: { gpPass: boolean | null; bsPass: boolean | null };
  };
}

const ARM_LABELS: Record<string, string> = {
  gemini_flash: "Gemini 3.5 Flash-Lite (Cloud)",
  gpt4o: "GPT-4o 2024-08-06 (Cloud)",
  base_zeroshot: "Llama-3 8B Zero-Shot + GBNF (Local)",
  qlora_v2: "QLoRA Adapter v2 + GBNF (Local)",
  qlora_v3: "QLoRA Adapter v3 + GBNF (Local)",
  qlora_v2_unconstrained: "QLoRA v2 Unconstrained (GBNF OFF)",
};

function fmtGbp(v: unknown): string {
  if (v === null || v === undefined || v === "" || Number(v) === 0) return "—";
  const n = Number(v);
  return Number.isFinite(n) ? `£${Math.round(n).toLocaleString("en-GB")}` : String(v);
}

function IdentityBadge({ label, pass }: { label: string; pass: boolean | null }) {
  if (pass === null) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-600">
        {label}: N/A
      </span>
    );
  }
  return pass ? (
    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-xs font-medium text-emerald-800">
      <CheckCircle2 className="h-3.5 w-3.5" /> {label}: PASS
    </span>
  ) : (
    <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2.5 py-0.5 text-xs font-medium text-rose-800">
      <XCircle className="h-3.5 w-3.5" /> {label}: FAIL
    </span>
  );
}

export default function BenchmarkClient({
  arms,
  pareto,
  stats,
  docIds,
}: {
  arms: ArmSummary[];
  pareto: ParetoRow[];
  stats: StatTestRow[];
  docIds: string[];
}) {
  const [activeTab, setActiveTab] = useState<"leaderboard" | "inspector">("leaderboard");
  const [selectedDoc, setSelectedDoc] = useState<string>(docIds[0] || "");
  const [audit, setAudit] = useState<DocAuditPayload | null>(null);
  const [loadingDoc, setLoadingDoc] = useState<boolean>(false);

  const sortedArms = [...arms].sort((a, b) => b.f1_micro_pct - a.f1_micro_pct);

  useEffect(() => {
    if (activeTab !== "inspector" || !selectedDoc) return;
    setLoadingDoc(true);
    fetch(`/api/research-benchmark/doc?id=${encodeURIComponent(selectedDoc)}`)
      .then((r) => r.json())
      .then((data) => setAudit(data))
      .catch(() => setAudit(null))
      .finally(() => setLoadingDoc(false));
  }, [activeTab, selectedDoc]);

  const keys = audit?.ground_truth?.[0]
    ? Object.keys(audit.ground_truth[0]).filter((k) => k !== "period_type")
    : [];

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-5">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wider text-blue-700">
              PROM06 MSc Dissertation Artefact • University of Sunderland
            </p>
            <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">
              Zero-Touch UK FRS 102 Financial Spreading Benchmark
            </h1>
            <p className="mt-0.5 text-sm text-slate-600">
              Frozen Company-Disjoint Hold-Out Cohort (N = 100 Filings, 3,468 Targets, ±£2 Tolerance)
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              onClick={() => setActiveTab("leaderboard")}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                activeTab === "leaderboard"
                  ? "bg-slate-900 text-white"
                  : "border border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
              }`}
            >
              <Activity className="h-4 w-4" />
              6-Arm Leaderboard & Pareto
            </button>
            <button
              onClick={() => setActiveTab("inspector")}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-medium transition ${
                activeTab === "inspector"
                  ? "bg-slate-900 text-white"
                  : "border border-slate-300 bg-white text-slate-700 hover:bg-slate-100"
              }`}
            >
              <FileText className="h-4 w-4" />
              Document Audit & 3-Statement Export
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-8 px-6 py-8">
        {/* Top KPI Strip */}
        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500">
              <span>STAGE 1 OPTICAL CEILING</span>
              <Cpu className="h-4 w-4 text-blue-600" />
            </div>
            <p className="mt-2 text-2xl font-bold text-slate-900">87.37%</p>
            <p className="mt-1 text-xs text-slate-600">Docling + 2.0× EasyOCR (5.96 GB VRAM, −52.95% pages)</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500">
              <span>GBNF FSA STRUCTURAL GAIN</span>
              <Scale className="h-4 w-4 text-emerald-600" />
            </div>
            <p className="mt-2 text-2xl font-bold text-emerald-700">+26.05 pp</p>
            <p className="mt-1 text-xs text-slate-600">DOC-micro 100.0% vs 67.0% (p = 3.00e-11, 0.00 GB VRAM)</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500">
              <span>HYBRID IDENTITY+CHUNK ROUTER</span>
              <GitBranch className="h-4 w-4 text-indigo-600" />
            </div>
            <p className="mt-2 text-2xl font-bold text-indigo-700">79.99% F1</p>
            <p className="mt-1 text-xs text-slate-600">32% local @ $0.00 • 9.52 s/doc • $2.66/1k (−21.1% cost)</p>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500">
              <span>CLOUD FRONTIER PLATEAU</span>
              <Activity className="h-4 w-4 text-amber-600" />
            </div>
            <p className="mt-2 text-2xl font-bold text-slate-900">83.58% F1</p>
            <p className="mt-1 text-xs text-slate-600">Gemini 3.5 Flash-Lite vs GPT-4o 81.07% (p = 1.42e-05)</p>
          </div>
        </section>

        {activeTab === "leaderboard" ? (
          <>
            {/* 6-Arm Leaderboard */}
            <section className="rounded-xl border border-slate-200 bg-white shadow-sm">
              <div className="border-b border-slate-200 px-6 py-4">
                <h2 className="text-lg font-semibold text-slate-900">
                  Stage 2 FinCL Benchmark Leaderboard (6 Experimental Arms)
                </h2>
                <p className="text-xs text-slate-500">
                  Identical frozen Stage 1 Markdown inputs across all local (RTX 3060 12 GB) and cloud models.
                </p>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="bg-slate-50 text-xs uppercase text-slate-500">
                    <tr>
                      <th className="px-4 py-3">Experimental Arm</th>
                      <th className="px-3 py-3 text-right">DOC %</th>
                      <th className="px-3 py-3 text-right">F1-micro %</th>
                      <th className="px-3 py-3 text-right">S(0.2) %</th>
                      <th className="px-3 py-3 text-right">Key-F1 %</th>
                      <th className="px-3 py-3 text-right">GP Id %</th>
                      <th className="px-3 py-3 text-right">BS Id %</th>
                      <th className="px-3 py-3 text-right">Lat (s)</th>
                      <th className="px-3 py-3 text-right">VRAM</th>
                      <th className="px-4 py-3 text-right">$/1k</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {sortedArms.map((r) => (
                      <tr key={r.arm} className="hover:bg-slate-50">
                        <td className="px-4 py-3 font-medium text-slate-900">
                          {ARM_LABELS[r.arm] || r.arm}
                        </td>
                        <td className="px-3 py-3 text-right">{r.doc_micro_pct.toFixed(1)}%</td>
                        <td className="px-3 py-3 text-right font-bold text-blue-800">
                          {r.f1_micro_pct.toFixed(2)}%
                        </td>
                        <td className="px-3 py-3 text-right">{r.composite_l02_pct.toFixed(2)}%</td>
                        <td className="px-3 py-3 text-right">{r.key_f1_micro_pct.toFixed(2)}%</td>
                        <td className="px-3 py-3 text-right">{r.gp_identity_pct.toFixed(1)}%</td>
                        <td className="px-3 py-3 text-right">{r.bs_identity_pct.toFixed(1)}%</td>
                        <td className="px-3 py-3 text-right">{r.mean_inference_sec.toFixed(2)}s</td>
                        <td className="px-3 py-3 text-right">
                          {r.peak_vram_gb ? `${r.peak_vram_gb.toFixed(2)} GB` : "Cloud"}
                        </td>
                        <td className="px-4 py-3 text-right font-mono">
                          ${r.cost_per_1000_usd.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>

            {/* Hybrid Router Pareto + Statistical Tests */}
            <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
              <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
                <div className="border-b border-slate-200 px-6 py-4">
                  <h2 className="text-base font-semibold text-slate-900">
                    Deterministic Hybrid Identity-Gated Router (Pareto Frontier)
                  </h2>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 uppercase text-slate-500">
                      <tr>
                        <th className="px-4 py-2.5">Routing Policy</th>
                        <th className="px-3 py-2.5 text-right">Local %</th>
                        <th className="px-3 py-2.5 text-right">F1 %</th>
                        <th className="px-3 py-2.5 text-right">Lat (s)</th>
                        <th className="px-4 py-2.5 text-right">$/1k</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {pareto.map((p) => (
                        <tr
                          key={p.policy}
                          className={
                            p.policy.includes("OR Multi-Chunk") ? "bg-indigo-50/60 font-semibold" : ""
                          }
                        >
                          <td className="px-4 py-2.5">{p.policy}</td>
                          <td className="px-3 py-2.5 text-right">{p.local_resolved_pct.toFixed(1)}%</td>
                          <td className="px-3 py-2.5 text-right text-blue-800">
                            {p.f1_micro_pct.toFixed(2)}%
                          </td>
                          <td className="px-3 py-2.5 text-right">{p.mean_latency_s.toFixed(2)}s</td>
                          <td className="px-4 py-2.5 text-right font-mono">
                            ${p.cost_per_1k_usd.toFixed(2)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="rounded-xl border border-slate-200 bg-white shadow-sm">
                <div className="border-b border-slate-200 px-6 py-4">
                  <h2 className="text-base font-semibold text-slate-900">
                    Paired Wilcoxon Signed-Rank Tests (N = 100, 10k Bootstrap CIs)
                  </h2>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 uppercase text-slate-500">
                      <tr>
                        <th className="px-4 py-2.5">Comparison</th>
                        <th className="px-2 py-2.5 text-right">Diff (pp)</th>
                        <th className="px-2 py-2.5 text-right">Wilcoxon p</th>
                        <th className="px-2 py-2.5 text-right">Cohen d</th>
                        <th className="px-4 py-2.5 text-right">W/L/T</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {stats.map((s) => (
                        <tr key={s.comparison}>
                          <td className="px-4 py-2 font-medium">{s.comparison}</td>
                          <td className="px-2 py-2 text-right font-semibold text-emerald-700">
                            +{s.mean_diff_pp.toFixed(2)}
                          </td>
                          <td className="px-2 py-2 text-right font-mono">
                            {s.wilcoxon_p.toExponential(2)}
                          </td>
                          <td className="px-2 py-2 text-right">+{s.cohens_d.toFixed(2)}</td>
                          <td className="px-4 py-2 text-right font-mono">
                            {s.wins_a}/{s.wins_b}/{s.ties}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </section>
          </>
        ) : (
          /* Document Audit Inspector & 3-Statement Export */
          <section className="space-y-6">
            <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <div className="flex flex-wrap items-center gap-3">
                <label className="text-sm font-semibold text-slate-700" htmlFor="doc-select">
                  Hold-Out Filing (N = 100):
                </label>
                <select
                  id="doc-select"
                  value={selectedDoc}
                  onChange={(e) => setSelectedDoc(e.target.value)}
                  className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm font-mono text-slate-900"
                >
                  {docIds.map((id) => (
                    <option key={id} value={id}>
                      {id}
                    </option>
                  ))}
                </select>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <a
                  href={`/api/research-benchmark/doc?id=${encodeURIComponent(selectedDoc)}&arm=gemini_flash&export=csv`}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-blue-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-blue-800"
                >
                  <Download className="h-3.5 w-3.5" /> Export 3-Statement CSV (Cloud)
                </a>
                <a
                  href={`/api/research-benchmark/doc?id=${encodeURIComponent(selectedDoc)}&arm=base_zeroshot&export=csv`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                >
                  <Download className="h-3.5 w-3.5" /> Export CSV (Local SLM)
                </a>
                <a
                  href={`/api/research-benchmark/doc?id=${encodeURIComponent(selectedDoc)}&arm=gemini_flash&export=json`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
                >
                  <Download className="h-3.5 w-3.5" /> Export JSON
                </a>
              </div>
            </div>

            {loadingDoc || !audit ? (
              <div className="rounded-xl border border-slate-200 bg-white p-10 text-center text-sm text-slate-500">
                Loading frozen Stage 1 Markdown and multi-arm extraction audit trail...
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
                {/* Left: Stage 1 Markdown Source */}
                <div className="rounded-xl border border-slate-200 bg-white shadow-sm lg:col-span-5">
                  <div className="border-b border-slate-200 px-4 py-3">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Stage 1 Docling + 2.0× EasyOCR Markdown ({audit.doc_id}.md)
                    </h3>
                  </div>
                  <pre className="max-h-[620px] overflow-auto whitespace-pre-wrap bg-slate-950 p-4 font-mono text-[11px] leading-relaxed text-slate-200">
                    {audit.markdown}
                  </pre>
                </div>

                {/* Right: 21-Key Normalised 3-Statement Audit Table */}
                <div className="rounded-xl border border-slate-200 bg-white shadow-sm lg:col-span-7">
                  <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-3">
                    <h3 className="text-sm font-semibold text-slate-900">
                      Normalised 21-Key FRS 102 Audit (Current Year)
                    </h3>
                    <div className="flex flex-wrap gap-2">
                      <IdentityBadge label="Local GP" pass={audit.identities.base_zeroshot.gpPass} />
                      <IdentityBadge label="Local BS" pass={audit.identities.base_zeroshot.bsPass} />
                      <IdentityBadge label="Cloud GP" pass={audit.identities.gemini_flash.gpPass} />
                      <IdentityBadge label="Cloud BS" pass={audit.identities.gemini_flash.bsPass} />
                    </div>
                  </div>
                  <div className="max-h-[620px] overflow-auto">
                    <table className="w-full text-left text-xs">
                      <thead className="sticky top-0 bg-slate-50 uppercase text-slate-500">
                        <tr>
                          <th className="px-3 py-2.5">FRS 102 Key</th>
                          <th className="px-3 py-2.5 text-right">iXBRL Truth (CY)</th>
                          <th className="px-3 py-2.5 text-right">Local Base (CY)</th>
                          <th className="px-3 py-2.5 text-right">Cloud Flash (CY)</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono">
                        {keys.map((k) => (
                          <tr key={k} className="hover:bg-slate-50">
                            <td className="px-3 py-2 font-sans font-medium text-slate-800">{k}</td>
                            <td className="px-3 py-2 text-right text-slate-900">
                              {fmtGbp(audit.ground_truth?.[0]?.[k])}
                            </td>
                            <td className="px-3 py-2 text-right text-indigo-800">
                              {fmtGbp(audit.predictions.base_zeroshot?.[0]?.[k])}
                            </td>
                            <td className="px-3 py-2 text-right text-emerald-800">
                              {fmtGbp(audit.predictions.gemini_flash?.[0]?.[k])}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}
          </section>
        )}
      </main>
    </div>
  );
}
