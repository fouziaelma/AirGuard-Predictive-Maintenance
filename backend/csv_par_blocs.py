"""Lecture intégrale des CSV sans charger toutes les lignes brutes en mémoire."""
import csv
import io
import math

import numpy as np
import pandas as pd

LIGNES_PAR_BLOC = 100_000


def blocs_csv(file, options, colonnes=None):
    separateur = options.get('separateur', ',')
    decimal = options.get('decimal', '.')

    if separateur not in [',', ';', '\t'] or decimal not in ['.', ',']:
        raise ValueError('Séparateur ou décimale invalide.')

    file.file.seek(0)

    texte = io.TextIOWrapper(
        file.file,
        encoding='utf-8-sig',
        newline='',
    )

    try:
        entete = next(
            csv.reader(texte, delimiter=separateur),
            [],
        )
    finally:
        texte.detach()

    if not entete:
        raise ValueError(
            'Le CSV est vide ou ne contient pas d’en-tête.'
        )

    # Nommer la première colonne d’index lorsqu’elle est sans nom.
    if not entete[0].strip():
        nom_index = 'index_csv'

        while nom_index in entete[1:]:
            nom_index = '_' + nom_index

        entete[0] = nom_index

    if (
        any(not c.strip() for c in entete)
        or len(entete) != len(set(entete))
    ):
        raise ValueError(
            'En-têtes vides ou dupliqués interdits.'
        )

    if colonnes is not None:
        absentes = set(colonnes) - set(entete)

        if absentes:
            raise ValueError(
                'Colonnes absentes du CSV : '
                + ', '.join(sorted(absentes))
            )

    file.file.seek(0)

    with pd.read_csv(
        file.file,
        sep=separateur,
        decimal=decimal,
        encoding='utf-8-sig',
        header=0,
        names=entete,
        usecols=colonnes,
        chunksize=LIGNES_PAR_BLOC,
    ) as lecteur:
        yield from lecteur


def inspecter_csv(file, options):
    total = 0
    colonnes, apercu = None, []
    for bloc in blocs_csv(file, options):
        total += len(bloc)
        if colonnes is None:
            colonnes = list(bloc.columns)
            apercu = bloc.head(3).astype(str).to_dict(orient='records')
    if not total:
        raise ValueError('Le CSV ne contient aucune mesure.')
    return {'colonnes': colonnes, 'lignes': total, 'apercu': apercu, 'lecture_par_blocs': True}


def preparer_csv(file, options):
    capteurs = options['capteurs']
    if not isinstance(capteurs, list) or not 1 <= len(capteurs) <= 20:
        raise ValueError('Choisir entre 1 et 20 capteurs.')
    noms = [c['signal'] for c in capteurs]
    if any(not isinstance(n, str) or not n.strip() for n in noms) or len(set(noms)) != len(noms):
        raise ValueError('Les noms de capteurs doivent être renseignés et uniques.')
    if any(not c.get('unite', '').strip() for c in capteurs):
        raise ValueError('Préciser l’unité de chaque capteur, même « sans unité ».')
    mode = options.get('frequence', 'brut')
    if mode not in ['minute', 'brut']:
        raise ValueError('Fréquence inconnue.')
    ecart = float(options.get('intervalle_secondes', 1))
    if mode == 'brut' and (not math.isfinite(ecart) or not 0 < ecart <= 60):
        raise ValueError('Intervalle attendu entre mesures : de 0 à 60 secondes, strictement positif.')
    minimum = max(1, math.ceil(60 / ecart * 2 / 3)) if mode == 'brut' else 1
    date_col = options['date_colonne']
    colonnes = list(dict.fromkeys([date_col] + [c['colonne'] for c in capteurs]))
    morceaux, attente = [], None
    premiere, precedente, total = None, None, 0

    def agreger(mesures):
        r = mesures.resample('1min', closed='left', label='right')
        segments = mesures.index.to_series().diff().dt.total_seconds().gt(3 * ecart).cumsum()
        nsegments = segments.resample('1min', closed='left', label='right').nunique()
        return r.mean().loc[(r.size() >= minimum) & (nsegments == 1)]

    for bloc in blocs_csv(file, options, colonnes):
        if bloc.empty:
            continue
        dates = pd.DatetimeIndex(pd.to_datetime(bloc[date_col], errors='raise')).rename(None)
        if dates.hasnans or dates.tz is not None:
            raise ValueError('Dates requises sans fuseau horaire, avec la même convention dans tous les fichiers.')
        if dates.has_duplicates or (precedente is not None and dates[0] == precedente):
            raise ValueError('Horodatages dupliqués : préciser les équipements séparément.')
        if not dates.is_monotonic_increasing or (precedente is not None and dates[0] < precedente):
            raise ValueError('Pour la lecture par blocs, trier le CSV par date croissante avant l’import.')
        premiere = dates[0] if premiere is None else premiere
        precedente = dates[-1]
        if precedente - premiere > pd.Timedelta(days=730):
            raise ValueError('La période dépasse deux ans : séparer les périodes dans des fichiers distincts.')
        total += len(bloc)
        mesures = pd.DataFrame(index=dates)
        for c in capteurs:
            valeurs = pd.to_numeric(bloc[c['colonne']], errors='raise').to_numpy(dtype=float)
            if not np.isfinite(valeurs).all():
                raise ValueError('Mesures absentes ou infinies : nettoyer le CSV avant analyse.')
            mesures[c['signal']] = valeurs
        if mode == 'minute':
            if not dates.equals(dates.floor('min')):
                raise ValueError('Le mode minute exige des dates alignées à la minute.')
            morceaux.append(mesures)
            continue
        if attente is not None:
            mesures = pd.concat([attente, mesures])
        derniere_minute = mesures.index[-1].floor('min')
        complets = mesures.index < derniere_minute
        if complets.any():
            minutes = agreger(mesures.loc[complets])
            if not minutes.empty:
                morceaux.append(minutes)
        attente = mesures.loc[~complets].copy()
    if mode == 'brut' and attente is not None:
        minutes = agreger(attente)
        if not minutes.empty:
            morceaux.append(minutes)
    if not morceaux:
        raise ValueError('Aucune minute exploitable. Vérifier la fréquence et la couverture des mesures.')
    resultat = pd.concat(morceaux)
    resultat.attrs['preparation'] = {
        'lecture_par_blocs': True, 'lignes_lues': int(total),
        'lignes_par_bloc': LIGNES_PAR_BLOC,
        'debut_csv': premiere.isoformat(), 'fin_csv': precedente.isoformat(),
        'minutes_exploitables': len(resultat),
    }
    return resultat
