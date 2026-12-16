"""Chargement et validation des scénarios de trafic simulé."""

from datetime import datetime, timedelta
from pathlib import Path

import yaml

_SELECTIONS = {"baseline", "lexical", "network", "product", "stale", "outage"}
_SAMPLE_FIELDS = ("selection", "intensity", "split", "bitext_fraction")


def _fraction(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"{name} doit être compris entre 0 et 1")
    return float(value)


def load_scenarios(path: Path) -> list[dict]:
    """Charge les scénarios et résout les paramètres hérités des rejeux.

    Les chemins de données sont résolus par le générateur. Les dates des
    scénarios sont des dates métier UTC simulées.
    """
    with Path(path).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict) or config.get("schema_version") != 1:
        raise ValueError("Version de configuration des scénarios invalide")
    split = config.get("split", "validation")
    if split not in {"validation", "test"}:
        raise ValueError("split doit être validation ou test")
    fraction = _fraction(config.get("bitext_fraction", 0.0), "bitext_fraction")
    seed = config.get("seed", 42)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed doit être un entier positif ou nul")
    entries = config.get("scenarios")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Liste de scénarios manquante")

    result, by_code, weeks = [], {}, set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Scénario invalide")
        row = dict(entry)
        code, week = row.get("code"), row.get("week")
        if not isinstance(code, str) or not code or code in by_code:
            raise ValueError("Code de scénario absent ou dupliqué")
        if type(week) is not int or week < 1 or week in weeks:
            raise ValueError(f"{code}: semaine invalide ou dupliquée")
        if row.get("phase") not in {"normal", "before", "after"}:
            raise ValueError(f"{code}: phase invalide")
        for key in ("official_corpus_version", "initial_index_corpus_version"):
            version = row.get(key)
            if version not in {"v1", "v2", "v3"}:
                raise ValueError(f"{code}: {key} invalide")
        try:
            date = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            if date.utcoffset() != timedelta(0):
                raise ValueError("UTC requis")
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise ValueError(f"{code}: timestamp UTC invalide") from exc
        replay = row.get("replay_of")
        if replay is not None:
            if replay not in by_code or any(key in row for key in _SAMPLE_FIELDS):
                raise ValueError(f"{code}: rejeu invalide ou paramètres de tirage redéfinis")
            source = by_code[replay]
            if source["official_corpus_version"] != row["official_corpus_version"]:
                raise ValueError(f"{code}: le rejeu doit garder le snapshot officiel")
            row.update({key: source[key] for key in _SAMPLE_FIELDS})
        else:
            row.setdefault("split", split)
            row.setdefault("bitext_fraction", fraction)
            row.setdefault("intensity", 0.0)
        if row.get("selection") not in _SELECTIONS or row["split"] not in {"validation", "test"}:
            raise ValueError(f"{code}: sélection ou split invalide")
        for key in ("intensity", "bitext_fraction"):
            row[key] = _fraction(row[key], key)
        row["seed"] = seed
        row.setdefault("requested_mode", "deterministic")
        if row["requested_mode"] not in {"deterministic", "offline", "local_first", "cloud_first"}:
            raise ValueError(f"{code}: mode invalide")
        if row.get("simulate_provider_failure", False) and row["requested_mode"] == "deterministic":
            raise ValueError(f"{code}: une panne nécessite un mode LLM")
        result.append(row)
        by_code[code] = row
        weeks.add(week)
    return result
