"""Vérifie que la base nettoyée n'exécute plus l'ancien modèle."""
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
import authentification as auth
import historique as h
from main import app


class NettoyageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ancienne_base = h.BASE
        h.BASE = Path(self.tmp.name) / "tests.sqlite3"
        self.client = TestClient(app)

    def tearDown(self):
        h.BASE = self.ancienne_base
        self.tmp.cleanup()

    def connecter(self):
        mot = "Compte_Verification_2026!"
        auth.creer_premier_admin("admin", "Admin", mot)
        self.assertEqual(self.client.post("/auth/login", json={
            "identifiant": "admin", "mot_de_passe": mot,
        }).status_code, 200)

    def test_sante_annonce_integration_et_execution_isolee(self):
        sante = self.client.get("/health").json()
        self.assertTrue(sante["ok"])
        self.assertFalse(sante["modele_charge_dans_processus_api"])
        self.assertTrue(sante["integration_tcn_backend"])

    def test_import_tcn_exige_connexion_et_fichier(self):
        self.assertEqual(self.client.post("/analyser-csv").status_code, 401)
        self.connecter()
        self.assertEqual(self.client.post("/analyser-csv").status_code, 422)

    def test_rapports_affichent_uniquement_le_tcn_verifie(self):
        self.connecter()
        self.assertEqual(self.client.get("/modele").json()["identifiant"], "tcn_autoencoder")
        r = self.client.get("/interface/performances")
        self.assertEqual(r.status_code, 200)
        resultat = r.json()
        self.assertTrue(resultat["disponible"])
        self.assertEqual(resultat["resume"]["modele"], "tcn_autoencoder")
        self.assertEqual(len(resultat["comparaison"]), 4)


if __name__ == "__main__":
    unittest.main()
