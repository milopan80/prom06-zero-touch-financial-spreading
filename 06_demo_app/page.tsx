import fs from "node:fs";
import path from "node:path";
import type { Metadata } from "next";
import BenchmarkClient, {
  type ArmSummary,
  type ParetoRow,
  type StatTestRow,
} from "./BenchmarkClient";

export const dynamic = "force-dynamic";

export const metadata: Metadata = {
  title: "PROM06 FRS 102 Spreading Benchmark | Radix Private Markets",
  robots: { index: false, follow: false },
};

const RESEARCH_ROOT = "/mnt/nvme/prom06_final_deliverable";

export default function ResearchBenchmarkPage() {
  const sumDir = path.join(RESEARCH_ROOT, "outputs/summary_tables");
  const arms = JSON.parse(
    fs.readFileSync(path.join(sumDir, "fincl_benchmark_summary_holdout100.json"), "utf-8")
  ) as ArmSummary[];
  const pareto = JSON.parse(
    fs.readFileSync(path.join(sumDir, "hybrid_router_pareto_holdout100.json"), "utf-8")
  ) as ParetoRow[];
  const statsJson = JSON.parse(
    fs.readFileSync(path.join(sumDir, "statistical_significance_tests.json"), "utf-8")
  ) as { tests: StatTestRow[] };
  const gt = JSON.parse(
    fs.readFileSync(path.join(RESEARCH_ROOT, "data_manifests/holdout_ground_truth.json"), "utf-8")
  ) as Record<string, unknown>;

  const docIds = Object.keys(gt).sort();

  return (
    <BenchmarkClient
      arms={arms}
      pareto={pareto}
      stats={statsJson.tests}
      docIds={docIds}
    />
  );
}
