"""Découpage groupé et reproductible des requêtes Bitext."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer

RAW_PATH = Path("data/raw/bitext-telco-llm-chatbot-training-dataset.csv")
COLUMNS = ["query_id", "query", "category", "intent", "tags", "response", "group_id"]
SPLITS = ("train", "validation", "test")
RATIOS = np.array([0.70, 0.15, 0.15])
SIMILARITY = 0.90


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _normalize(text: str) -> str:
    """Normaliser uniquement pour le groupement, sans modifier le texte exporté."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


class _Groups:
    """Composantes connexes par union et recherche."""

    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def join(self, a: int, b: int) -> None:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def prepare_groups(frame: pd.DataFrame, *, similarity: float = SIMILARITY) -> pd.DataFrame:
    """Dédupliquer les textes identiques et réunir les formulations proches."""
    if not 0 < similarity <= 1:
        raise ValueError("La similarité doit appartenir à ]0, 1].")
    df = frame.copy().fillna("").astype(str)
    if "query" not in df and "instruction" in df:
        df = df.rename(columns={"instruction": "query"})
    required = {"query", "category", "intent", "tags", "response"}
    if not required.issubset(df.columns):
        raise ValueError(f"Colonnes manquantes : {sorted(required - set(df.columns))}")
    if df.empty or any(df[c].str.strip().eq("").any()
                       for c in ("query", "category", "intent", "response")):
        raise ValueError("Requête, catégorie, intention ou réponse vide.")
    df["_norm"] = df["query"].map(_normalize)
    if df["_norm"].eq("").any():
        raise ValueError("Une requête ne contient aucun caractère exploitable.")
    labels = df.groupby("_norm")[["category", "intent"]].nunique()
    if (labels > 1).any().any():
        raise ValueError("Une même requête normalisée possède des labels contradictoires.")
    if "query_id" in df:
        if df["query_id"].str.strip().eq("").any():
            raise ValueError("query_id vide.")
        if (df.groupby("query_id")["query"].nunique() > 1).any():
            raise ValueError("Un query_id désigne plusieurs requêtes.")
    norms = sorted(df["_norm"].unique())
    index = {text: i for i, text in enumerate(norms)}
    groups = _Groups(len(norms))
    existing = {}
    if "group_id" in df:
        for norm, gid in zip(df["_norm"], df["group_id"]):
            if gid.strip():
                if gid in existing:
                    groups.join(index[norm], existing[gid])
                else:
                    existing[gid] = index[norm]

    # Représentation sans apprentissage sur les données, utilisée pour le groupement.
    vectorizer = HashingVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), n_features=2**20,
        alternate_sign=False, binary=True, norm="l2", lowercase=False,
        dtype=np.float32,
    )
    x = vectorizer.transform(norms)
    xt = x.T.tocsr()
    for start in range(0, len(norms), 128):
        sims = (x[start:start + 128] @ xt).tocoo()
        selected = (sims.data >= similarity) & (sims.col > sims.row + start)
        for a, b in zip(sims.row[selected] + start, sims.col[selected]):
            groups.join(int(a), int(b))

    components = {}
    for i, norm in enumerate(norms):
        components.setdefault(groups.find(i), []).append(norm)
    old_ids = {}
    for gid, i in existing.items():
        old_ids.setdefault(groups.find(i), []).append(gid)
    group_ids = {}
    for root, members in components.items():
        gid = min(old_ids[root]) if root in old_ids else "g_" + _hash(
            json.dumps(members, ensure_ascii=False)
        )
        for norm in members:
            group_ids[norm] = gid
    df = df.sort_values(["_norm", "query"] + (["query_id"] if "query_id" in df else []))
    df = df.drop_duplicates("query").copy()
    if "query_id" not in df:
        df["query_id"] = df["query"].map(lambda t: "q_" + _hash(t))
    df["group_id"] = df["_norm"].map(group_ids)
    if df["query_id"].duplicated().any():
        raise ValueError("query_id non unique après déduplication.")
    if len(set(group_ids.values())) != len(components):
        raise ValueError("Collision d'identifiants de groupes.")
    return df[COLUMNS].reset_index(drop=True)


def split_groups(frame: pd.DataFrame, *, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Affecter chaque groupe entier avec une stratification approchée des intentions."""
    if not {"group_id", "intent"}.issubset(frame.columns):
        raise ValueError("Colonnes group_id et intent requises.")
    if any(frame[c].isna().any() or frame[c].astype(str).str.strip().eq("").any()
           for c in ("group_id", "intent")):
        raise ValueError("Groupe ou intention manquant.")
    table = pd.crosstab(frame["group_id"], frame["intent"]).sort_index()
    if len(table) < 3:
        raise ValueError("Au moins trois groupes distincts sont nécessaires.")
    values = table.to_numpy(dtype=float)
    target = RATIOS[:, None] * values.sum(axis=0)
    target_size = RATIOS * values.sum()
    counts = np.zeros_like(target)
    sizes = np.zeros(3)
    rng = np.random.default_rng(seed)
    jitter = rng.random(len(table))
    order = sorted(range(len(table)), key=lambda i: (-values[i].sum(), jitter[i]))
    assignment = np.empty(len(table), dtype=int)
    for i in order:
        v = values[i]
        active = np.flatnonzero(v)
        w = v[active]
        delta = ((2 * (counts[:, active] - target[:, active]) * w + w**2)
                 / np.maximum(target[:, active], 1)).sum(axis=1)
        size = v.sum()
        delta += 0.25 * (2 * (sizes - target_size) * size + size**2) / np.maximum(target_size, 1)
        dest = int(np.argmin(delta))
        assignment[i] = dest
        counts[dest] += v
        sizes[dest] += size

    # Conserver au moins un groupe de chaque intention dans l'entraînement.
    for col in np.flatnonzero(counts[0] == 0):
        if counts[0, col] > 0:
            continue
        candidates = [i for i in range(len(table)) if values[i, col] and assignment[i] != 0]
        i = min(candidates, key=lambda j: (values[j].sum(), j))
        counts[assignment[i]] -= values[i]
        counts[0] += values[i]
        assignment[i] = 0
    group_split = dict(zip(table.index, assignment))
    result = {
        name: frame[frame["group_id"].map(group_split).eq(i)]
        .sample(frac=1, random_state=seed + i).reset_index(drop=True)
        for i, name in enumerate(SPLITS)
    }
    if any(part.empty for part in result.values()):
        raise ValueError("Impossible de créer trois ensembles non vides avec ces groupes.")
    return result


def _write(path: Path, data: bytes) -> None:
    """Écrire un fichier par remplacement atomique."""
    tmp = None
    try:
        with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            tmp = Path(temp.name)
            temp.write(data)
        tmp.replace(path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def run_split(input_path: Path = RAW_PATH, output_dir: Path = Path("data/processed"),
              *, seed: int = 42) -> dict:
    """Produire les trois CSV et leur manifeste de provenance."""
    outputs = [output_dir / f"{name}.csv" for name in SPLITS] + [output_dir / "manifest.json"]
    if input_path.resolve() in {path.resolve() for path in outputs}:
        raise ValueError("Le fichier source ne peut pas être un fichier de sortie.")
    raw = input_path.read_bytes()
    source_hash = hashlib.sha256(raw).hexdigest()
    source = pd.read_csv(BytesIO(raw), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    prepared = prepare_groups(source)
    parts = split_groups(prepared, seed=seed)
    provenance = {}
    raw_manifest = input_path.parent / "manifest.json"
    if raw_manifest.exists():
        candidate = json.loads(raw_manifest.read_text(encoding="utf-8"))
        if candidate.get("sha256") == source_hash:
            provenance = {k: candidate.get(k) for k in
                          ("dataset_id", "source_revision", "source_url", "license", "publisher")}
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, part in parts.items():
        data = part.to_csv(index=False, lineterminator="\n").encode("utf-8")
        _write(output_dir / f"{name}.csv", data)
        files[name] = {
            "rows": len(part), "groups": int(part["group_id"].nunique()),
            "sha256": hashlib.sha256(data).hexdigest(),
            "intent_counts": {str(k): int(v) for k, v in part["intent"].value_counts().items()},
        }
    manifest = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "source_file": input_path.name, "source_sha256": source_hash,
        "source_provenance": provenance, "input_rows": len(source),
        "output_rows": len(prepared), "removed_duplicates": len(source) - len(prepared),
        "largest_group_rows": int(prepared["group_id"].value_counts().max()),
        "target_ratios": dict(zip(SPLITS, RATIOS.tolist())),
        "grouping": {
            "method": "normalized_exact_and_connected_char_hash_cosine",
            "similarity_threshold": SIMILARITY, "ngrams": [3, 5],
            "features": 2**20, "existing_groups_preserved": True,
            "deduplication": "exact_original_query",
        },
        "stratification": "greedy_group_intent_and_size",
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                     "scikit_learn": sklearn.__version__},
        "splits": files,
    }
    _write(output_dir / "manifest.json",
           json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8"))
    return manifest


def main() -> None:
    """Exécuter le split depuis la racine du projet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    manifest = run_split(args.input, args.output_dir, seed=args.seed)
    print(json.dumps({k: manifest[k] for k in ("input_rows", "output_rows",
                     "removed_duplicates")}, ensure_ascii=False))
    for name, info in manifest["splits"].items():
        print(f"{name}: {info['rows']} lignes, {info['groups']} groupes")


if __name__ == "__main__":
    main()
