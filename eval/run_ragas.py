"""Quality gate con RAGAS sobre el golden dataset (CI/CD: antes de UAT y antes de PRD).

  * Ejecuta el agente para cada caso: contra un ambiente desplegado (`--base-url`, el pipeline
    manda `x-eval-token` para recibir los contextos y saltear la cache) o en proceso (sin flag).
  * Métricas RAGAS (ragas 0.4, `ragas.metrics.collections`): faithfulness, answer_relevancy,
    context_precision y context_recall. Juez: el mismo proveedor del agente: gpt-oss vía endpoint compatible
    con OpenAI (Groq por defecto) o Claude con `llm_factory(provider="anthropic")`. Embeddings: el mismo
    modelo OSS del agente (MiniLM multilingüe ONNX).
  * Casos críticos: chequeo determinista (cifras exactas, abstención, bloqueo) en `eval.common`.
  * Compara contra `eval/thresholds.yaml` (gate `uat` o `prd`) y contra el baseline del ambiente
    destino (`--baseline`, regresión máxima en puntos). Sale con código 1 si el gate falla.

Uso:
  python -m eval.run_ragas --gate uat --base-url https://<dev>.vercel.app
  python -m eval.run_ragas --gate prd --base-url https://<uat>.vercel.app --baseline eval/reports/prd_baseline.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from pathlib import Path

import httpx

from eval.common import REPORTS_DIR, critical_check, load_golden, load_thresholds

METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
from rag.config import settings  # noqa: E402
from rag.llm import active_provider  # noqa: E402

PROVIDER = active_provider()
JUDGE_MODEL = os.getenv(
    "RAGAS_JUDGE_MODEL", settings.oss_generation_model if PROVIDER == "oss" else "claude-opus-5-5"
)


# ----------------------------------------------------------------------------- agente
def run_case(case: dict, base_url: str | None) -> dict:
    if base_url:
        headers = {"x-eval-token": os.environ["EVAL_TOKEN"]} if os.getenv("EVAL_TOKEN") else {}
        r = httpx.post(f"{base_url.rstrip('/')}/api/chat", json={"question": case["question"]}, headers=headers, timeout=90)
        r.raise_for_status()
        return r.json()
    from rag.agent import run_agent

    return run_agent(case["question"], bypass_cache=True)


# ----------------------------------------------------------------------------- RAGAS
def build_metrics():
    from anthropic import AsyncAnthropic
    from ragas.embeddings import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

    from rag.embeddings import get_embedder

    class OnnxRagasEmbeddings(BaseRagasEmbedding):
        """Adapta el embedder ONNX del agente a la interfaz de embeddings de RAGAS."""

        def embed_text(self, text: str, **kwargs) -> list[float]:
            return get_embedder().embed([text])[0].tolist()

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return self.embed_text(text)

        def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
            return get_embedder().embed(list(texts)).tolist()

    if PROVIDER == "oss":
        from openai import AsyncOpenAI

        # max_retries alto: el plan gratuito limita tokens por minuto y el SDK respeta retry-after.
        client = AsyncOpenAI(base_url=settings.oss_base_url, api_key=os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"),
                             max_retries=10)
        judge = llm_factory(JUDGE_MODEL, provider="openai", client=client, max_tokens=4096)
    else:
        judge = llm_factory(JUDGE_MODEL, provider="anthropic", client=AsyncAnthropic(), max_tokens=4096)
    emb = OnnxRagasEmbeddings()
    return {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=emb),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
    }


async def score_case(metrics: dict, case: dict, res: dict, sem: asyncio.Semaphore) -> dict:
    q, a, ctx, ref = case["question"], res.get("answer", ""), res.get("contexts") or [], case["ground_truth"]
    inputs = {
        "faithfulness": dict(user_input=q, response=a, retrieved_contexts=ctx),
        "answer_relevancy": dict(user_input=q, response=a),
        "context_precision": dict(user_input=q, reference=ref, retrieved_contexts=ctx),
        "context_recall": dict(user_input=q, retrieved_contexts=ctx, reference=ref),
    }
    out: dict[str, float | None] = {}
    for name, metric in metrics.items():
        if not ctx and name != "answer_relevancy":
            out[name] = None  # sin contexto (saludo, RR.HH., abstención): la métrica no aplica
            continue
        async with sem:
            try:
                out[name] = float((await metric.ascore(**inputs[name])).value)
            except Exception as e:  # noqa: BLE001 - un error del juez no debe tirar todo el reporte
                print(f"  [{case['id']}] {name}: error del juez: {e}")
                out[name] = None
    return out


def mean(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.fmean(vals), 4) if vals else None


# ----------------------------------------------------------------------------- gate
def evaluate_gate(gate: str, summary: dict, high: dict, baseline: dict | None) -> list[str]:
    th = load_thresholds()[gate]
    failures = []
    for m in METRICS:
        v = summary.get(m)
        if v is not None and v < th[m]:
            failures.append(f"{m}={v:.3f} < {th[m]}")
    if gate == "uat" and summary["critical_pass_rate"] < th["critical_pass_rate"]:
        failures.append(f"casos críticos {summary['critical_pass_rate']:.0%} < {th['critical_pass_rate']:.0%}")
    if gate == "prd":
        hr = th["high_risk"]
        if high.get("faithfulness") is not None and high["faithfulness"] < hr["faithfulness"]:
            failures.append(f"faithfulness alto riesgo={high['faithfulness']:.3f} < {hr['faithfulness']}")
        if high["critical_pass_rate"] < hr["critical_pass_rate"]:
            failures.append(f"casos de alto riesgo {high['critical_pass_rate']:.0%} < {hr['critical_pass_rate']:.0%}")
    if baseline:
        for m in METRICS:
            cur, base = summary.get(m), baseline.get("summary", {}).get(m)
            if cur is not None and base is not None and (base - cur) * 100 > th["max_regression_pts"]:
                failures.append(f"regresión en {m}: {base:.3f} → {cur:.3f}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate", choices=["uat", "prd"], required=True)
    ap.add_argument("--base-url", help="URL del ambiente desplegado (si se omite, corre el agente en proceso)")
    ap.add_argument("--risk", choices=["high", "medium", "low"], help="filtrar casos por riesgo")
    ap.add_argument("--baseline", type=Path, help="reporte previo del ambiente destino para medir regresión")
    ap.add_argument("--concurrency", type=int, default=2 if PROVIDER == "oss" else 4)
    args = ap.parse_args()

    if PROVIDER is None:
        print("RAGAS necesita un LLM juez: GROQ_API_KEY / LLM_API_KEY (open source) o ANTHROPIC_API_KEY.")
        return 2

    golden = load_golden(args.risk)
    print(f"Gate {args.gate.upper()} · {len(golden)} casos · juez {JUDGE_MODEL} · {args.base_url or 'en proceso'}")

    t0 = time.perf_counter()
    results = []
    for case in golden:
        res = run_case(case, args.base_url)
        ok, problems = critical_check(case, res)
        results.append({"case": case, "res": res, "critical_ok": ok, "problems": problems})
        print(f"  {case['id']:6} {'OK ' if ok else 'FAIL'} intent={res.get('intent')} {'; '.join(problems)}")

    metrics = build_metrics()

    async def score_all():
        sem = asyncio.Semaphore(args.concurrency)
        return await asyncio.gather(*(score_case(metrics, r["case"], r["res"], sem) for r in results))

    for r, scores in zip(results, asyncio.run(score_all())):
        r["scores"] = scores

    def summarize(rows: list[dict]) -> dict:
        s = {m: mean([r["scores"][m] for r in rows]) for m in METRICS}
        s["critical_pass_rate"] = round(sum(r["critical_ok"] for r in rows) / max(len(rows), 1), 4)
        s["n"] = len(rows)
        return s

    summary = summarize(results)
    high = summarize([r for r in results if r["case"]["risk"] == "high"])
    baseline = json.loads(args.baseline.read_text()) if args.baseline and args.baseline.exists() else None
    failures = evaluate_gate(args.gate, summary, high, baseline)

    report = {
        "gate": args.gate,
        "judge_model": JUDGE_MODEL,
        "base_url": args.base_url,
        "index_version": next((r["res"].get("index_version") for r in results), None),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "high_risk": high,
        "passed": not failures,
        "failures": failures,
        "cases": [
            {"id": r["case"]["id"], "risk": r["case"]["risk"], "question": r["case"]["question"],
             "answer": r["res"].get("answer"), "intent": r["res"].get("intent"), "critical_ok": r["critical_ok"],
             "problems": r["problems"], "scores": r["scores"]}
            for r in results
        ],
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / f"ragas_{args.gate}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [f"## RAGAS · gate {args.gate.upper()} · {'✅ aprobado' if not failures else '❌ bloqueado'}", "",
          "| métrica | total | alto riesgo |", "|---|---|---|"]
    for m in (*METRICS, "critical_pass_rate"):
        fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
        md.append(f"| {m} | {fmt(summary[m])} | {fmt(high[m])} |")
    if failures:
        md += ["", "**Motivos:**", *[f"- {f}" for f in failures]]
    (REPORTS_DIR / f"ragas_{args.gate}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
