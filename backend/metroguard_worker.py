"""Calcul TCN exécuté avec le Python isolé de MetroGuard, jamais avec un fit.

Moteur et poids : firathdr/metroguard-ml, Fırat Yavaş, licence MIT.
Le mode evaluation_2020 reproduit le protocole sur le CSV intégral vérifié.
Le mode fichier calcule les scores sur toutes les fenêtres valides de l'import.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

REVISION = "967a150f7cea092364707ccf2445e73ad8dc68c0"
CSV_REFERENCE = "db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24"
EMPREINTES = {
    "model_bundle.joblib": "ba47d107991e5632ca92ca327898d599dbaca1b04b055a60b399c692e78cc03d",
    "tcn_autoencoder.pt": "364a1b6292d1ea9da6bb6a8c4d0be3234b117997c20cf0a735dc66695b596c6c",
}


class DonneesInvalides(ValueError):
    pass


def empreinte(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for bloc in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloc)
    return h.hexdigest()


def charger(depot):
    for nom, attendu in EMPREINTES.items():
        path = depot / "artifacts/release" / nom
        if not path.is_file() or empreinte(path) != attendu:
            raise RuntimeError("Poids préentraînés absents ou différents de la version MetroGuard vérifiée.")
    sys.path.insert(0, str(depot / "src"))
    import torch
    from metroguard.artifacts import load_bundle
    from metroguard.config import load_config
    from metroguard.models import TemporalConvAutoencoder

    torch.set_num_threads(2)
    config = load_config(depot / "configs/default.yaml")
    politique = (config.alert.ewma_alpha, config.alert.persistence_hits,
                 config.alert.persistence_window, config.alert.merge_minutes,
                 config.alert.cooldown_hours, config.alert.early_warning_hours,
                 config.alert.late_boundary_hours)
    if politique != (0.2, 3, 4, 30, 6, 24, 2):
        raise RuntimeError("La politique d'alerte diffère de la configuration vérifiée.")
    if (config.data.expected_samples_per_bin, config.data.minimum_coverage) != (30, 0.8):
        raise RuntimeError("La préparation des mesures diffère de la configuration vérifiée.")
    bundle = load_bundle(depot / "artifacts/release/model_bundle.joblib")
    if (bundle.bin_minutes, bundle.sequence_bins) != (5, 12):
        raise RuntimeError("Format des fenêtres incompatible avec le modèle vérifié.")
    checkpoint = torch.load(depot / "artifacts/release/tcn_autoencoder.pt", map_location="cpu", weights_only=True)
    model = TemporalConvAutoencoder(int(checkpoint["feature_count"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return config, bundle, model


def regrouper_episodes(episodes, ecart_heures=2.0, duree_min=60.0, ratio_min=10.0):
    """Fusionne les épisodes proches, puis sépare les alertes confirmées (durables et fortes)
    des signaux faibles. Retourne (confirmes, faibles)."""
    from datetime import datetime, timedelta

    fusionnes = []
    for ep in sorted(episodes, key=lambda e: e["debut"]):
        debut = datetime.fromisoformat(ep["debut"])
        fin = datetime.fromisoformat(ep["fin"])
        if fusionnes and debut - fusionnes[-1]["_fin"] <= timedelta(hours=ecart_heures):
            cur = fusionnes[-1]
            cur["_fin"] = max(cur["_fin"], fin)
            cur["valeur_extreme"] = max(cur["valeur_extreme"], ep["valeur_extreme"])
            cur["nb_confirmations"] += ep.get("nb_confirmations", 1)
        else:
            cur = dict(ep)
            cur["_debut"], cur["_fin"] = debut, fin
            fusionnes.append(cur)

    confirmes, faibles = [], []
    for cur in fusionnes:
        duree = (cur["_fin"] - cur["_debut"]).total_seconds() / 60
        limite = cur.get("limite") or 0
        ratio = cur["valeur_extreme"] / limite if limite else 0
        cur["debut"] = cur["confirmation"] = cur.pop("_debut").isoformat()
        cur["fin"] = cur.pop("_fin").isoformat()
        cur["duree_minutes"] = duree
        (confirmes if duree >= duree_min and ratio >= ratio_min else faibles).append(cur)
    return confirmes, faibles


def calculer(csv_path, depot, periode):
    config, bundle, model = charger(depot)
    import numpy as np
    import pandas as pd
    from metroguard.schema import SENSOR_COLUMNS, _canonical_name, normalize_raw_frame, validate_digital_ranges
    from metroguard.features import aggregate_causal_bins
    from metroguard.windows import build_windows, split_windows
    from metroguard.models import autoencoder_score
    from metroguard.alerts import apply_alert_policy

    source_sha = empreinte(csv_path)
    if periode == "evaluation_2020" and source_sha != CSV_REFERENCE:
        raise DonneesInvalides("L'évaluation 2020 attend le CSV intégral déjà vérifié. Choisir la période fichier pour un extrait ou un autre import compatible.")
    try:
        table = pd.read_csv(csv_path, low_memory=False)
        noms = [_canonical_name(c) for c in table.columns]
        if len(set(noms)) != len(noms):
            raise DonneesInvalides("Des colonnes deviennent identiques après normalisation de leurs noms.")
        if "timestamp" in noms:
            dates = pd.to_datetime(table.iloc[:, noms.index("timestamp")], errors="raise")
            if dates.duplicated().any():
                raise DonneesInvalides("Dates dupliquées : corriger le CSV avant l'analyse.")
        raw = normalize_raw_frame(table)
    except DonneesInvalides:
        raise
    except (ValueError, TypeError, UnicodeError, pd.errors.ParserError) as e:
        raise DonneesInvalides("CSV MetroPT-3 illisible ou incomplet : " + str(e)) from e
    del table
    if pd.DatetimeIndex(raw.timestamp).tz is not None:
        raise DonneesInvalides("Conserver les dates sans fuseau du CSV MetroPT-3.")
    if not np.isfinite(raw[SENSOR_COLUMNS].to_numpy(dtype=float)).all():
        raise DonneesInvalides("Les capteurs contiennent des valeurs manquantes ou infinies.")
    anomalies = validate_digital_ranges(raw)
    if anomalies:
        raise DonneesInvalides("Les capteurs numériques doivent être binaires : " + "; ".join(anomalies))
    cadence = float(raw.timestamp.diff().dt.total_seconds().dropna().median())
    if not math.isfinite(cadence) or not 8 <= cadence <= 12:
        raise DonneesInvalides("Ce TCN attend les données brutes MetroPT-3 à environ 10 secondes. Les CSV 2022 à 1 Hz et les données à la minute ne conviennent pas à cette version.")
    features = aggregate_causal_bins(raw, bin_minutes=bundle.bin_minutes, expected_samples=config.data.expected_samples_per_bin)
    windows = build_windows(features, sequence_bins=bundle.sequence_bins, bin_minutes=bundle.bin_minutes, minimum_coverage=config.data.minimum_coverage)
    if windows.feature_names != bundle.feature_names:
        raise RuntimeError("Les variables calculées ne correspondent pas à celles du modèle.")
    used = split_windows(windows, config)["test"] if periode == "evaluation_2020" else windows
    if len(used.values) == 0:
        raise DonneesInvalides("Aucune fenêtre exploitable : fournir au moins une heure de mesures suffisamment complètes. Environ 75 minutes sont recommandées pour appliquer la confirmation sur quatre scores.")
    scores, _ = autoencoder_score(model, bundle.scaler.transform(used.values))
    scores = bundle.normalizers["tcn_autoencoder"].transform(scores)
    if not np.isfinite(scores).all():
        raise DonneesInvalides("Les scores sont non finis : vérifier les unités et l'échelle des mesures.")
    seuil = float(bundle.thresholds["tcn_autoencoder"])
    alerts = apply_alert_policy(used.end_times, scores, seuil, config.alert)
    timeline = alerts.timeline
    episodes = []
    for row in alerts.episodes.itertuples(index=False):
        maximum = float(timeline.loc[timeline.timestamp.between(row.start, row.end), "smoothed_score"].max())
        episodes.append({
            "signal": "score_tcn", "origine": "anomalie",
            "debut": row.start.isoformat(), "confirmation": row.start.isoformat(),
            "fin": row.end.isoformat(), "duree_minutes": float(row.duration_minutes),
            "valeur_extreme": maximum, "limite": seuil,
            "gravite": "a_qualifier", "nb_confirmations": 1,
            "message": "Alerte précoce : comportement inhabituel détecté. Vérification de l'équipement recommandée.",
        })
    # Filtrage : fusion des épisodes proches (2 h), puis on ne garde comme alertes confirmées
    # que les épisodes d'au moins 60 minutes dont le pic dépasse 10 fois la limite.
    # Les autres sont des signaux faibles, conservés dans `signaux_faibles`.
    episodes, signaux_faibles = regrouper_episodes(episodes)
    # Les scores affichés sont des points réellement calculés, sans interpolation.
    indices = np.unique(np.linspace(0, len(timeline) - 1, min(2000, len(timeline)), dtype=int))
    historique = [{
        "timestamp": row.timestamp.isoformat(), "score": float(row.smoothed_score),
        "score_non_lisse": float(row.score), "alerte": bool(row.alert),
    } for row in timeline.iloc[indices].itertuples(index=False)]
    avertissements = [
        "Le score est un score d'anomalie, sans probabilité calibrée de panne.",
        "Chaque CSV est analysé séparément : aucun état n'est transféré depuis l'import précédent.",
        "La politique d'alerte reproduit le traitement historique de MetroGuard ; ce n'est pas un contrôleur en temps réel validé.",
    ]
    if len(timeline) < config.alert.persistence_window:
        avertissements.append("Moins de quatre scores : l'historique disponible ne permet pas encore toute la confirmation.")
    resultat = {
        "type_analyse": "metroguard", "identifiant_modele": "tcn_autoencoder",
        "modele": "TCN autoencodeur préentraîné MetroGuard", "statut_modele": "prototype_experimental",
        "periode_selectionnee": periode, "entrainement_effectue": False, "seuil_modifie": False,
        "seuil": seuil, "pas_minutes": 5, "lignes_csv": len(raw), "pas_median_secondes": cadence,
        "debut_donnees": raw.timestamp.iloc[0].isoformat(), "fin_donnees": raw.timestamp.iloc[-1].isoformat(),
        "debut_periode": used.end_times[0].isoformat(), "derniere_mesure": used.end_times[-1].isoformat(),
        "fenetres_scorees": len(timeline), "minutes_evaluees": 5 * len(timeline),
        "nombre_alertes_confirmees": len(episodes), "episodes": episodes,
        "dates_confirmation": [e["confirmation"] for e in episodes],
        "temps_en_alerte_pct": float(100 * timeline.alert.mean()),
        "score_max": float(timeline.smoothed_score.max()), "historique": historique,
        "historique_echantillonne": len(indices) < len(timeline),
        "historique_points_total": len(timeline), "avertissements": avertissements,
        "configuration_utilisee": {
            "moteur": "tcn_autoencoder", "revision": REVISION, "seuil": seuil,
            "bin_minutes": 5, "sequence_bins": 12,
            "alerte": {"ewma_alpha": 0.2, "confirmations": 3, "fenetre_scores": 4, "fusion_minutes": 30, "repos_heures": 6},
        },
        "provenance": {"source": "https://github.com/firathdr/metroguard-ml", "revision": REVISION,
                       "csv_sha256": source_sha, "poids_sha256": EMPREINTES["tcn_autoencoder.pt"],
                       "bundle_sha256": EMPREINTES["model_bundle.joblib"]},
        "evaluation_historique": None,
    }
    if periode == "evaluation_2020":
        from metroguard.metrics import evaluate_alerts
        metriques, events = evaluate_alerts(timeline, alerts.episodes, early_warning_hours=24, late_boundary_hours=2)
        resultat["evaluation_historique"] = {
            "metriques": metriques,
            "par_panne": json.loads(events.to_json(orient="records", date_format="iso")),
            "protocole": "Chevauchement avec la fenêtre de 24 à 2 heures avant chacun des quatre incidents rapportés.",
        }
    return resultat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depot", required=True, type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--periode", choices=["fichier", "evaluation_2020"], default="fichier")
    parser.add_argument("--sortie", required=True, type=Path)
    parser.add_argument("--verifier", action="store_true")
    args = parser.parse_args()
    try:
        if args.verifier:
            _, bundle, _ = charger(args.depot.resolve())
            contenu = {"ok": True, "modele_charge": True, "seuil": float(bundle.thresholds["tcn_autoencoder"]), "revision": REVISION}
        elif args.csv is None:
            raise DonneesInvalides("CSV requis.")
        else:
            contenu = calculer(args.csv.resolve(), args.depot.resolve(), args.periode)
        code = 0
    except DonneesInvalides as e:
        contenu = {"erreur": str(e), "type_erreur": "donnees"}; code = 2
    except Exception as e:
        contenu = {"erreur": "Calcul TCN indisponible : " + str(e), "type_erreur": "environnement"}; code = 3
    args.sortie.write_text(json.dumps(contenu, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())