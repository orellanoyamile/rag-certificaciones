"""Evaluación determinista (sin LLM) que corre en cada Pull Request.

  * retrieval: hit@k y MRR del buscador híbrido contra `expected_chunks` del golden dataset.
  * routing:   el grafo LangGraph en modo offline (sin API key) enruta bien saludo / RR.HH. /
               fuera de alcance / prompt injection y el chequeo crítico pasa.

Uso: python -m eval.retrieval_eval [--k 5] [--no-gate]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from eval.common import REPORTS_DIR, critical_check, ids_of, load_golden, load_thresholds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--no-gate", action="store_true", help="solo reporta, no falla")
    args = ap.parse_args()

    # Forzamos modo offline: la evaluación de PR tiene que ser gratis y reproducible.
    os.environ["RAG_LOAD_DOTENV"] = "0"
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_FORCE_ENABLE", "LLM_API_KEY", "GROQ_API_KEY", "REDIS_URL"):
        os.environ.pop(var, None)

    from rag.agent import run_agent
    from rag.embeddings import get_embedder
    from rag.retrieval import get_index

    index, emb = get_index(), get_embedder()
    golden = load_golden()
    th = load_thresholds()["retrieval"]

    rows, hits, rr = [], 0, 0.0
    scored = [c for c in golden if c["expected_chunks"]]
    for case in scored:
        results, _ = index.hybrid_search(case["question"], emb.embed_query(case["question"]), top_k=args.k)
        got = ids_of([r.to_dict() for r in results])
        ranks = [got.index(e) + 1 for e in case["expected_chunks"] if e in got]
        first = min(ranks) if ranks else None
        hits += first is not None
        rr += 1 / first if first else 0
        rows.append({"id": case["id"], "risk": case["risk"], "hit": first is not None, "rank": first, "top": got[: args.k]})

    routing_ok, routing_rows = 0, []
    for case in golden:
        t0 = time.perf_counter()
        res = run_agent(case["question"])
        ok, problems = critical_check(case, res) if not case["must_contain"] else (True, [])
        # En modo offline la respuesta es extractiva: solo evaluamos routing/abstención/bloqueo.
        if case["must_contain"]:
            ok = (not case["expected_intent"]) or res["intent"] in case["expected_intent"]
            problems = [] if ok else [f"intent={res['intent']}"]
        routing_ok += ok
        routing_rows.append({"id": case["id"], "ok": ok, "intent": res["intent"], "problems": problems,
                             "ms": round((time.perf_counter() - t0) * 1000)})

    metrics = {
        f"hit_at_{args.k}": round(hits / len(scored), 4),
        "mrr": round(rr / len(scored), 4),
        "routing_accuracy": round(routing_ok / len(golden), 4),
        "n_retrieval": len(scored),
        "n_routing": len(golden),
        "index_version": index.version,
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "retrieval_eval.json").write_text(
        json.dumps({"metrics": metrics, "retrieval": rows, "routing": routing_rows}, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nRetrieval  hit@{args.k}={metrics[f'hit_at_{args.k}']:.3f}  MRR={metrics['mrr']:.3f}  (n={len(scored)})")
    for r in rows:
        if not r["hit"] or (r["rank"] or 99) > 1:
            print(f"  {r['id']:6} rank={r['rank']}  top={r['top'][:3]}")
    print(f"Routing    accuracy={metrics['routing_accuracy']:.3f}  (n={len(golden)})")
    for r in routing_rows:
        if not r["ok"]:
            print(f"  {r['id']:6} {r['problems']}")

    failures = []
    if metrics.get(f"hit_at_{args.k}", 0) < th["hit_at_5"]:
        failures.append(f"hit@{args.k} < {th['hit_at_5']}")
    if metrics["mrr"] < th["mrr"]:
        failures.append(f"MRR < {th['mrr']}")
    if metrics["routing_accuracy"] < th["routing_accuracy"]:
        failures.append(f"routing < {th['routing_accuracy']}")
    if failures and not args.no_gate:
        print("GATE FALLIDO:", "; ".join(failures))
        return 1
    print("GATE OK" if not failures else "Gate omitido (--no-gate)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
