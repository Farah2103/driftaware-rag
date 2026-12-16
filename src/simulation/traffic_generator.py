"""Génération reproductible de trafic fictif à partir des sources versionnées."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

_DATA_DIR = Path(__file__).resolve().parents[2] / "data"
_CONTEXT_FIELDS = (
    "query_id", "week", "scenario", "timestamp", "official_corpus_version",
)
_FIELDS = (
    "query_id", "query", "language", "intent", "category", "topic", "is_ood",
    "expected_documents", "answerable", "reference_answer",
)
_NETWORK_TOPICS = {"network", "coverage", "signal", "mobile_network"}
_NETWORK_INTENTS = {"report_problem", "report_poor_signal_coverage"}


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _golden(data_dir: Path, split: str):
    folder = data_dir / "evaluation"
    manifest = _read_json(folder / "manifest.json")
    raw = (folder / f"{split}.jsonl").read_bytes()
    group_raw = (folder / "query_groups.json").read_bytes()
    for content, key in ((raw, f"{split}_sha256"), (group_raw, "query_groups_sha256")):
        if hashlib.sha256(content).hexdigest() != manifest.get(key):
            raise ValueError(f"Golden Dataset modifié ou manifest invalide : {key}")
    groups = json.loads(group_raw)
    rows = {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        qid, version = row["query_id"], row["official_corpus_version"]
        group = groups.get(qid)
        if not group or group.get("split") != split or not group.get("group_id"):
            raise ValueError(f"Groupe absent ou split incohérent : {qid}")
        if version not in {"v1", "v2", "v3"} or (qid, version) in rows:
            raise ValueError(f"Annotation dupliquée ou version invalide : {qid}/{version}")
        if any(key not in row for key in _FIELDS):
            raise ValueError(f"Annotation incomplète : {qid}")
        docs, answerable, answer = (
            row["expected_documents"], row["answerable"], row["reference_answer"]
        )
        if answerable is None:
            if docs is not None or answer is not None:
                raise ValueError(f"Annotation partielle : {qid}")
        elif type(answerable) is not bool or not isinstance(docs, list):
            raise ValueError(f"Annotation invalide : {qid}")
        elif answerable != bool(docs) or answerable != (answer is not None):
            raise ValueError(f"Répondabilité incohérente : {qid}")
        rows[qid, version] = ({key: row[key] for key in _FIELDS}, group["group_id"])
    if not rows:
        raise ValueError("Golden Dataset vide")
    return rows


def _bitext(data_dir: Path, split: str):
    path = data_dir / "processed" / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"CSV Bitext traité absent : {path}")
    rows, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"query_id", "query", "category", "intent", "group_id"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Colonnes Bitext manquantes : {path}")
        for source in reader:
            qid = source["query_id"]
            if not qid or qid in seen or not source["query"] or not source["group_id"]:
                raise ValueError(f"Ligne Bitext invalide ou dupliquée : {qid}")
            seen.add(qid)
            row = dict.fromkeys(_FIELDS)
            row.update(query_id=qid, query=source["query"], language="en",
                       category=source["category"], intent=source["intent"])
            rows.append((row, "bitext:" + source["group_id"]))
    if not rows:
        raise ValueError(f"CSV Bitext vide : {path}")
    return sorted(rows, key=lambda item: item[0]["query_id"])


class _Deck:
    """Tire sans remise jusqu'à épuisement, puis mélange à nouveau."""

    def __init__(self, rows, rng):
        self.rows, self.rng, self.pending = list(rows), rng, []

    def draw(self):
        if not self.rows:
            raise ValueError("Aucune requête disponible pour ce scénario")
        if not self.pending:
            self.pending = list(self.rows)
            self.rng.shuffle(self.pending)
        return self.pending.pop()


def _label_key(row):
    docs = row["expected_documents"]
    refs = None if docs is None else tuple(sorted(
        (d["document_id"], d["version"]) for d in docs
    ))
    return (row["intent"], row["category"], row["is_ood"], refs,
            row["answerable"], row["reference_answer"])


def _changed(before, after) -> bool:
    old = before["expected_documents"]
    new = after["expected_documents"]
    if not old or new is None:
        return False
    current = {(d["document_id"], d["version"]) for d in new}
    return any((d["document_id"], d["version"]) not in current for d in old)


def generate_traffic(scenario: dict, *, seed: int, n_queries: int) -> list[dict]:
    """Produit les lignes de trafic avec vérité terrain séparée du contexte RAG.

    Un rejeu utilise les mêmes paramètres de sélection, seed et n_queries que
    sa source. Le runner devra créer un request_id neuf à chaque appel RAG.
    """
    if type(n_queries) is not int or not 1 <= n_queries <= 1000:
        raise ValueError("n_queries doit être compris entre 1 et 1000")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed doit être un entier positif ou nul")
    split = scenario.get("split", "validation")
    if split not in {"validation", "test"}:
        raise ValueError("split doit être validation ou test")
    selection = scenario["selection"]
    if selection not in {"baseline", "lexical", "network", "product", "stale", "outage"}:
        raise ValueError("Sélection inconnue")
    for key in ("intensity", "bitext_fraction"):
        value = scenario.get(key, 0.0)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not 0 <= value <= 1:
            raise ValueError(f"{key} invalide")
    intensity = scenario.get("intensity", 0.0)
    fraction = scenario.get("bitext_fraction", 0.0)
    data_dir = Path(scenario.get("data_dir", _DATA_DIR))
    version = scenario["official_corpus_version"]
    golden = _golden(data_dir, split)
    current = sorted(
        (item for (qid, v), item in golden.items() if v == version),
        key=lambda item: item[0]["query_id"],
    )
    if not current:
        raise ValueError(f"Aucune annotation pour {version}")
    # Écarte les questions 5G de la référence antérieure au lancement.
    baseline = [item for item in current if (item[0]["topic"] or "").casefold() != "5g"]
    if not baseline:
        raise ValueError("Référence sans requête disponible")

    bitext = []
    needs_base = selection in {"baseline", "lexical", "network", "outage"} or intensity < 1
    if fraction > 0 and needs_base:
        bitext = _bitext(data_dir, split)
        if {r["query_id"] for r, _ in bitext} & {qid for qid, _ in golden}:
            raise ValueError("Identifiants Bitext et Golden en conflit")

    target = []
    if selection == "network":
        target = [item for item in current if item[0]["intent"] in _NETWORK_INTENTS
                  and (item[0]["topic"] or "").casefold() in _NETWORK_TOPICS]
    elif selection == "product":
        for item in current:
            row = item[0]
            before = golden.get((row["query_id"], "v1"))
            if ((row["topic"] or "").casefold() == "5g" and row["answerable"] is True
                    and before and before[0]["answerable"] is False):
                target.append(item)
    elif selection == "stale":
        for item in current:
            before = golden.get((item[0]["query_id"], "v2"))
            if before and _changed(before[0], item[0]):
                target.append(item)
    if selection in {"network", "product", "stale"} and intensity > 0 and not target:
        raise ValueError(f"Aucune annotation adaptée au scénario {selection}")

    alternatives = defaultdict(list)
    if selection == "lexical":
        for item in current + bitext:
            row, group = item
            alternatives[(group, _label_key(row))].append(row)

    rng, lexical_rng = random.Random(seed), random.Random(seed ^ 0x5EED)
    gold_deck, bitext_deck, target_deck = (
        _Deck(baseline, rng), _Deck(bitext, rng), _Deck(target, rng)
    )

    def draw_base():
        if fraction and rng.random() < fraction:
            return bitext_deck.draw()
        return gold_deck.draw()

    traffic = []
    for _ in range(n_queries):
        if selection in {"network", "product", "stale"} and rng.random() < intensity:
            row, group = target_deck.draw()
        else:
            row, group = draw_base()
        if selection == "lexical" and lexical_rng.random() < intensity:
            candidates = [r for r in alternatives[(group, _label_key(row))]
                          if r["query"] != row["query"]]
            if candidates:
                row = lexical_rng.choice(candidates)
        event = {key: row[key] for key in _FIELDS}
        # Les listes d'annotations ne sont pas partagées entre événements.
        if event["expected_documents"] is not None:
            event["expected_documents"] = [dict(d) for d in event["expected_documents"]]
        event.update(week=scenario["week"], timestamp=scenario["timestamp"],
                     scenario=scenario["code"], official_corpus_version=version)
        traffic.append(event)
    return traffic


def build_rag_context(row: dict, *, campaign_id: str, request_id: str) -> dict:
    """Ne transmet que les métadonnées autorisées, jamais les labels."""
    if not campaign_id or not request_id:
        raise ValueError("campaign_id et request_id sont requis")
    return {"campaign_id": campaign_id, "request_id": request_id,
            **{key: row[key] for key in _CONTEXT_FIELDS}}
