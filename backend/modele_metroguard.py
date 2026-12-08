"""Pont FastAPI vers le TCN installé à l'intérieur du projet AirGuard."""
from __future__ import annotations
import csv
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from fastapi import HTTPException

RACINE = Path(__file__).resolve().parents[1]
VERROU = threading.Lock()
JOURNAL = logging.getLogger(__name__)
DERNIER_CHARGEMENT_REUSSI = False


def chemins_moteur():
    depot = (RACINE / "models" / "moteur_tcn").resolve()
    python = RACINE / ".venv_modele" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return depot, python


def etat_moteur():
    depot, python = chemins_moteur()
    requis = [depot / "src/metroguard", depot / "configs/default.yaml",
              depot / "artifacts/release/model_bundle.joblib", depot / "artifacts/release/tcn_autoencoder.pt", python]
    disponible = all(p.exists() for p in requis)
    return {"disponible": disponible, "integration_backend": True,
            "execution": "python_isole_metroguard",
            "dernier_chargement_tcn_reussi": DERNIER_CHARGEMENT_REUSSI,
            "message": "Import TCN actif ; poids chargés dans un processus isolé à chaque analyse." if disponible else
                       "Modèle local incomplet. Lancer python demarrer_backend_tcn.py depuis le dossier AirGuard pour préparer son environnement."}


def informations_modele():
    contenu = json.loads((RACINE / "models/metroguard.json").read_text(encoding="utf-8"))
    contenu.update(integration_backend=True, etat_moteur=etat_moteur())
    contenu["colonnes_requises"] = ["timestamp", "TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Oil_temperature", "Motor_current", "COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]
    contenu["alias_acceptes"] = {"DV_electric": "DV_eletric"}
    contenu["cadence_attendue_secondes"] = 10
    contenu["periodes"] = {"fichier": "Toutes les fenêtres valides de l'import", "evaluation_2020": "Reproduction du test publié sur le CSV 2020 intégral vérifié"}
    return contenu


def _lancer(csv_path, periode, sortie, verifier=False):
    global DERNIER_CHARGEMENT_REUSSI
    depot, python = chemins_moteur()
    commande = [str(python), "-u", str(Path(__file__).with_name("metroguard_worker.py")), "--depot", str(depot), "--sortie", str(sortie)]
    if verifier:
        commande.append("--verifier")
    else:
        commande.extend(["--csv", str(csv_path), "--periode", periode])
    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    try:
        delai = int(os.environ.get('AIRGUARD_TCN_TIMEOUT_SECONDES', '3600'))
        process = subprocess.run(commande, cwd=RACINE, env=env, capture_output=True, timeout=max(60, delai), check=False)
    except subprocess.TimeoutExpired as e:
        raise HTTPException(504, "Le calcul dépasse le délai configuré. Adapter AIRGUARD_TCN_TIMEOUT_SECONDES au volume du fichier.") from e
    except OSError as e:
        raise HTTPException(503, "Impossible de lancer le Python isolé de MetroGuard.") from e
    if not sortie.is_file():
        JOURNAL.error("Moteur TCN arrêté : %s", process.stderr.decode("utf-8", errors="replace")[-1600:])
        raise HTTPException(503, "Le moteur TCN n'a pas produit de résultat. Vérifier son environnement et les messages du terminal backend.")
    try:
        resultat = json.loads(sortie.read_text(encoding="utf-8"))
    except (ValueError, OSError) as e:
        raise HTTPException(503, "Résultat du moteur TCN illisible.") from e
    if process.returncode != 0 or "erreur" in resultat:
        raise HTTPException(400 if resultat.get("type_erreur") == "donnees" else 503, resultat.get("erreur", "Le calcul TCN a échoué."))
    DERNIER_CHARGEMENT_REUSSI = True
    return resultat


def calculer_import(fichier, periode="fichier", demonstration=False, verifier=False):
    if periode not in {"fichier", "evaluation_2020"}:
        raise HTTPException(400, "Période inconnue.")
    if not etat_moteur()["disponible"]:
        raise HTTPException(503, etat_moteur()["message"])
    if not VERROU.acquire(blocking=False):
        raise HTTPException(409, "Une analyse TCN est déjà en cours. Attendre sa fin.")
    try:
        with tempfile.TemporaryDirectory(prefix="airguard_tcn_") as dossier:
            dossier = Path(dossier)
            entree = dossier / "donnees.csv"
            if demonstration:
                entree = chemins_moteur()[0] / "data/demo/replay.csv"
                if not entree.is_file():
                    raise HTTPException(503, "L'extrait historique MetroGuard est introuvable.")
            elif not verifier:
                fichier.seek(0)
                with entree.open("wb") as destination:
                    shutil.copyfileobj(fichier, destination, length=1024 * 1024)
            resultat = _lancer(entree, periode, dossier / "resultat.json", verifier=verifier)
            if demonstration:
                resultat["demonstration"] = "Extrait historique MetroPT-3 du 29–30 mai 2020 ; ce n'est pas une évaluation globale des quatre incidents."
            return resultat
    finally:
        VERROU.release()


def rapport_evaluation():
    dossier = RACINE / "resultats_metroguard"
    resultat = {
        "disponible": False,
        "date": None,
        "resume": None,
        "comparaison": [],
        "modele": informations_modele(),
        "limite": (
            "Reproduction historique sur quatre incidents MetroPT-3 2020. "
            "Les alertes précoces chevauchent la fenêtre de 24 à 2 heures avant l'incident. "
            "Une alerte d'anomalie ne constitue pas un diagnostic de panne."
        ),
    }
    resume = dossier / "resume.json"
    if not resume.is_file():
        return resultat
    contenu = json.loads(resume.read_text(encoding="utf-8-sig"))
    # Ne jamais présenter les anciens rapports 2022 comme ceux du TCN.
    if contenu.get("modele") != "tcn_autoencoder":
        return resultat
    resultat.update(
        disponible=True,
        date=datetime.fromtimestamp(resume.stat().st_mtime, timezone.utc).isoformat(),
        resume=contenu,
    )
    fichier = dossier / "resultats_pannes.csv"
    if fichier.is_file():
        with fichier.open(encoding="utf-8-sig", newline="") as f:
            resultat["comparaison"] = list(csv.DictReader(f))
    return resultat
