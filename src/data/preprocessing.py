"""Prétraitement des données Bitext avant le split."""

import hashlib
import io
import json
import unicodedata

from pathlib import Path

import pandas as pd

from src.data.download import (
    FILENAME,
    EXPECTED_COLUMNS,
    verify_checksum,
)

RAW_PATH = Path("data/raw") / FILENAME

def grouping_key(text: str) -> str:
    """
    Construire une clé de comparaison pour repérer
    les formulations presque identiques.

    Le texte original n'est pas modifié.
    """

    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()
    text = " ".join(text.split())

    return text

def generate_query_id(text: str) -> str:
    """Générer un identifiant stable à partir de la question."""

    text_hash = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    return f"BT-{text_hash}"

def preprocess_dataframe(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:

    """Nettoyer les données et produire un rapport."""

    # 1. Vérification du schéma.
    if (
        set(df.columns) != EXPECTED_COLUMNS
        or len(df.columns) != len(EXPECTED_COLUMNS)
    ):
        raise ValueError("Schéma Bitext incorrect.")

    data = df.copy()

    initial_count = len(data)

    # 2. Harmonisation des types.
    for column in data.columns:
        data[column] = data[column].astype("string")

    # 3. Suppression des lignes sans champs essentiels.
    essential_columns = [
        "instruction",
        "intent",
        "category",
    ]

    missing = data[essential_columns].apply(
        lambda col: col.fillna("").str.strip().eq("")
    ).any(axis=1)

    missing_count = int(missing.sum())

    data = data.loc[~missing].copy()

    # Nettoyer uniquement les labels.
    data["intent"] = data["intent"].str.strip()
    data["category"] = data["category"].str.strip()

    # Ne pas supprimer une question à cause d'un tag
    # ou d'une réponse absente.
    data["tags"] = data["tags"].fillna("")
    data["response"] = data["response"].fillna("")

    # 4. Détection des questions avec labels contradictoires.
    data["_grouping_key"] = (
        data["instruction"].map(grouping_key)
    )

    label_counts = (
        data.groupby("_grouping_key")[
            ["intent", "category"]
        ].nunique()
    )

    conflicting_keys = label_counts.index[
        (label_counts["intent"] > 1)
        | (label_counts["category"] > 1)
    ]

    conflicting_mask = data["_grouping_key"].isin(
        conflicting_keys
    )

    conflicting_count = int(conflicting_mask.sum())

    data = data.loc[~conflicting_mask].copy()

    # 5. Suppression des questions exactement identiques.
    before_duplicates = len(data)

    data = data.drop_duplicates(
        subset=["instruction"],
        keep="first"
    )

    duplicate_count = before_duplicates - len(data)

    # 6. Renommer instruction en query.
    data = data.rename(
        columns={"instruction": "query"}
    )

    # 7. Génération des identifiants stables.
    data["query_id"] = data["query"].map(
        generate_query_id
    )

    # 8. Réorganisation des colonnes.
    data = data[
        [
            "query_id",
            "query",
            "category",
            "intent",
            "tags",
            "response",
        ]
    ].reset_index(drop=True)

    # 9. Vérifications finales.
    if data.empty:
        raise ValueError("Aucune donnée valide restante.")

    if not data["query_id"].is_unique:
        raise ValueError("Identifiants dupliqués.")

    if not data["query"].is_unique:
        raise ValueError("Questions dupliquées restantes.")

    # 10. Rapport de prétraitement.
    report = {
        "initial_rows": initial_count,
        "missing_essential_rows_removed": missing_count,
        "conflicting_groups": len(conflicting_keys),
        "conflicting_rows_removed": conflicting_count,
        "duplicate_questions_removed": duplicate_count,
        "final_rows": len(data),
        "intent_count": data["intent"].nunique(),
        "category_count": data["category"].nunique(),
    }

    return data, report

def prepare_dataset(
    raw_path: Path = RAW_PATH,
) -> tuple[pd.DataFrame, dict]:

    """Charger et prétraiter le dataset Bitext vérifié."""

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {raw_path}"
        )

    raw_bytes = raw_path.read_bytes()

    # Vérifier que le fichier source n'a pas été modifié.
    verify_checksum(raw_bytes)

    df = pd.read_csv(
        io.BytesIO(raw_bytes),
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )

    return preprocess_dataframe(df)

def main() -> None:

    data, report = prepare_dataset()

    print("\nRapport de prétraitement :")

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nDimensions finales :", data.shape)

    print("\nColonnes :", data.columns.tolist())

    print("\nAperçu des données :")

    print(
        data[["query_id", "query", "intent"]]
        .head()
        .to_string(index=False)
    )

if __name__ == "__main__":
    main()