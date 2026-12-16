"""Vérifie les huit semaines de trafic sans RAG ni services scientifiques."""
import argparse
import sys
from pathlib import Path

from src.simulation.runner import _prepare_traffic
from src.simulation.scenarios import load_scenarios
from src.simulation.traffic_generator import build_rag_context

ROOT = Path(__file__).resolve().parents[1]
_CONTEXT_KEYS = {
    "campaign_id", "request_id", "query_id", "week", "scenario",
    "timestamp", "official_corpus_version",
}
_EVENT_METADATA = {"week", "scenario", "timestamp"}


def validate_traffic(scenarios, traffic):
    """Vérifie les rejeux, les annotations absentes et le contexte autorisé."""
    summaries = []
    for scenario in scenarios:
        code = scenario["code"]
        rows = traffic[code]
        if not rows:
            raise ValueError(f"{code} : trafic vide")
        for i, row in enumerate(rows):
            if row["answerable"] is None and (
                row["expected_documents"] is not None or row["reference_answer"] is not None
            ):
                raise ValueError(f"{code} : annotation partielle")
            context = build_rag_context(
                row, campaign_id="CHECK", request_id=f"CHECK-{scenario['week']}-{i}"
            )
            if set(context) != _CONTEXT_KEYS:
                raise ValueError(f"{code} : contexte RAG contenant des champs inattendus")
        source = scenario.get("replay_of")
        if source:
            def content(row):
                return {k: v for k, v in row.items() if k not in _EVENT_METADATA}
            if [content(r) for r in rows] != [content(r) for r in traffic[source]]:
                raise ValueError(f"{code} : rejeu différent de {source}")
        summaries.append((scenario["week"], code, len(rows),
                          len({r["query_id"] for r in rows}),
                          sum(r["answerable"] is None for r in rows)))
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", type=Path, default=ROOT / "configs/scenarios.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--n-queries", type=int, default=300)
    args = parser.parse_args()
    try:
        scenarios = load_scenarios(args.scenarios)
        seed = scenarios[0]["seed"] if args.seed is None else args.seed
        scenarios = [dict(s, data_dir=str(args.data_dir.resolve())) for s in scenarios]
        first = _prepare_traffic(scenarios, seed, args.n_queries)
        second = _prepare_traffic(scenarios, seed, args.n_queries)
        if first != second:
            raise ValueError("Le trafic diffère entre deux exécutions avec la même seed")
        summaries = validate_traffic(scenarios, first)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Contrôle du trafic échoué : {exc}", file=sys.stderr)
        return 1

    print(f"Seed {seed} | {args.n_queries} requêtes par scénario")
    for week, code, n, unique, unannotated in summaries:
        print(f"S{week:02d} {code} | lignes={n} | query_id distincts={unique}"
              f" | sans annotation={unannotated}")
    print("Reproductibilité, rejeux et contexte sans labels vérifiés.")
    print("Contrôle du trafic uniquement. Aucun appel RAG ni calcul de drift.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
