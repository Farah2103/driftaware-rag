"""Téléchargement reproductible du dataset Bitext Telco."""

import csv
import hashlib
import io
import json
import re

from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen


DATASET_ID = "bitext/Bitext-telco-llm-chatbot-training-dataset"

REVISION = "eacc593a96d75ec6da0887f081ff0dfc442fccab"

FILENAME = "bitext-telco-llm-chatbot-training-dataset.csv"

EXPECTED_SHA256 = (
    "0905820a880783d1a00f92d4f519488479"
    "f9eefe770cbfb5737f9462135d6c12"
)

BASE_URL = f"https://huggingface.co/datasets/{DATASET_ID}"

CSV_URL = f"{BASE_URL}/resolve/{REVISION}/{FILENAME}"

CARD_URL = f"{BASE_URL}/resolve/{REVISION}/README.md"

LICENSE = "cdla-sharing-1.0"

EXPECTED_COLUMNS = {
    "tags", "instruction", "category", "intent", "response"
}


def fetch_bytes(url: str) -> bytes:
    """Télécharger un fichier."""

    with urlopen(url, timeout=120) as response:
        return response.read()


def compute_sha256(data: bytes) -> str:
    """Calculer l'empreinte du fichier."""

    return hashlib.sha256(data).hexdigest()


def verify_checksum(data: bytes) -> str:
    """Vérifier l'intégrité du fichier."""

    sha256 = compute_sha256(data)

    if sha256 != EXPECTED_SHA256:
        raise ValueError("Empreinte SHA-256 incorrecte.")

    return sha256


def inspect_csv(data: bytes) -> dict:
    """Vérifier le schéma et compter les observations."""

    reader = csv.DictReader(
        io.StringIO(data.decode("utf-8-sig"), newline=""),
        strict=True,
    )

    columns = reader.fieldnames or []

    if set(columns) != EXPECTED_COLUMNS or len(columns) != 5:
        raise ValueError(f"Colonnes invalides : {columns}")

    row_count = 0
    intents = set()
    categories = set()

    for row in reader:

        if None in row or any(v is None for v in row.values()):
            raise ValueError("Ligne CSV mal formée.")

        row_count += 1

        if row["intent"].strip():
            intents.add(row["intent"])

        if row["category"].strip():
            categories.add(row["category"])

    if row_count == 0:
        raise ValueError("Dataset vide.")

    return {
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "intent_count": len(intents),
        "category_count": len(categories),
    }


def verify_license(card: bytes) -> None:
    """Vérifier la licence dans la fiche officielle."""

    content = card.decode("utf-8-sig")

    if not re.search(
        r"(?m)^license:\s*cdla-sharing-1\.0\s*$",
        content,
    ):
        raise ValueError("Licence non confirmée.")


def atomic_write(path: Path, data: bytes) -> None:
    """Enregistrer un fichier de manière atomique."""

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        temporary_path.write_bytes(data)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def download(raw_dir: Path = Path("data/raw")) -> dict:
    """Télécharger et vérifier le dataset."""

    raw_dir.mkdir(parents=True, exist_ok=True)

    csv_path = raw_dir / FILENAME
    card_path = raw_dir / "README.md"
    manifest_path = raw_dir / "manifest.json"

    already_exists = csv_path.exists()

    # Téléchargement du CSV.
    if already_exists:
        print("Dataset déjà présent.")
        csv_data = csv_path.read_bytes()
    else:
        print("Téléchargement du dataset...")
        csv_data = fetch_bytes(CSV_URL)

    # Vérification de l'intégrité et du schéma.
    sha256 = verify_checksum(csv_data)
    schema = inspect_csv(csv_data)

    # Vérification de la licence.
    if card_path.exists():
        card_data = card_path.read_bytes()
    else:
        card_data = fetch_bytes(CARD_URL)

    verify_license(card_data)

    now = datetime.now(timezone.utc).isoformat()
    acquired_at = None if already_exists else now

    if already_exists and manifest_path.exists():
        previous = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        if (
            previous.get("sha256") == sha256
            and previous.get("source_revision") == REVISION
        ):
            acquired_at = previous.get("acquired_at")

    # Création du manifest de provenance.
    manifest = {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "publisher": "Bitext Innovations (2024)",
        "source_url": BASE_URL,
        "download_url": CSV_URL,
        "source_revision": REVISION,
        "filename": FILENAME,
        "license": LICENSE,
        "license_url": "https://cdla.dev/sharing-1-0/",
        "sha256": sha256,
        "size_bytes": len(csv_data),
        "acquired_at": acquired_at,
        "verified_at": now,
        **schema,
    }

    if not already_exists:
        atomic_write(csv_path, csv_data)

    if not card_path.exists():
        atomic_write(card_path, card_data)

    atomic_write(
        manifest_path,
        json.dumps(
            manifest,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8"),
    )

    return manifest


if __name__ == "__main__":
    manifest = download()

    print("\nDataset validé avec succès !")
    print(json.dumps(manifest, indent=2))