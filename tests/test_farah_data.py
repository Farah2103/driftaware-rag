import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import src.data.download as downloader


# Données fictives réservées aux tests.
TEST_CSV = (
    "tags,instruction,category,intent,response\n"
    "BC,Help with my bill,BILLING,"
    "dispute_invoice,Contact support\n"
).encode("utf-8")

TEST_CARD = b"---\nlicense: cdla-sharing-1.0\n---"


class TestFarahData(unittest.TestCase):

    def test_sha256(self):
        """Vérifier le calcul SHA-256."""

        result = downloader.compute_sha256(b"abc")

        expected = (
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad"
        )

        self.assertEqual(result, expected)

    def test_invalid_checksum(self):
        """Détecter un fichier corrompu."""

        with self.assertRaises(ValueError):
            downloader.verify_checksum(b"invalid file")

    def test_valid_schema(self):
        """Accepter un schéma valide."""

        result = downloader.inspect_csv(TEST_CSV)

        self.assertEqual(result["row_count"], 1)
        self.assertEqual(result["column_count"], 5)
        self.assertEqual(result["intent_count"], 1)
        self.assertEqual(result["category_count"], 1)

    def test_invalid_schema(self):
        """Rejeter les colonnes incorrectes."""

        data = b"instruction,intent\nHello,greeting\n"

        with self.assertRaises(ValueError):
            downloader.inspect_csv(data)

    def test_empty_dataset(self):
        """Rejeter un dataset vide."""

        data = b"tags,instruction,category,intent,response\n"

        with self.assertRaises(ValueError):
            downloader.inspect_csv(data)

    def test_valid_license(self):
        """Accepter la licence attendue."""

        downloader.verify_license(TEST_CARD)

    def test_invalid_license(self):
        """Rejeter une licence différente."""

        with self.assertRaises(ValueError):
            downloader.verify_license(b"license: unknown")

    def test_download_and_cache(self):
        """Vérifier le téléchargement et la réutilisation locale."""

        with TemporaryDirectory() as directory:

            raw_dir = Path(directory)

            expected_hash = downloader.compute_sha256(TEST_CSV)

            with patch.object(
                downloader,
                "EXPECTED_SHA256",
                expected_hash,
            ):

                # Simuler le téléchargement sans réseau.
                with patch.object(
                    downloader,
                    "fetch_bytes",
                    side_effect=[TEST_CSV, TEST_CARD],
                ):

                    first_manifest = downloader.download(raw_dir)

                self.assertTrue(
                    (raw_dir / downloader.FILENAME).exists()
                )

                self.assertTrue(
                    (raw_dir / "manifest.json").exists()
                )

                # Vérifier que la deuxième exécution
                # ne nécessite aucun téléchargement.
                with patch.object(
                    downloader,
                    "fetch_bytes",
                    side_effect=AssertionError("Network forbidden"),
                ):

                    second_manifest = downloader.download(raw_dir)

                self.assertEqual(
                    first_manifest["sha256"],
                    second_manifest["sha256"],
                )

                self.assertEqual(
                    first_manifest["acquired_at"],
                    second_manifest["acquired_at"],
                )


if __name__ == "__main__":
    unittest.main()