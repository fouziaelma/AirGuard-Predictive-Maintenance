"""Surveillance par profils : aucune prédiction ML dans ce module."""
import csv
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Request
from surveillance_capteurs import episodes_hors_limite
from historique import enregistrer
from authentification import administrateur, utilisateur
from csv_par_blocs import inspecter_csv, preparer_csv
from equipements_catalogue import verifier_equipement_actif, verifier_non_supprime
from profils_catalogue import ids_profils_supprimes, verifier_profil_actif, verifier_profil_disponible

router = APIRouter(prefix='/capteurs', tags=['Surveillance par équipement'])
DOSSIER = Path(__file__).resolve().parents[1] / 'models' / 'equipements'


def identifiant(texte):
    if not isinstance(texte, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,60}', texte):
        raise ValueError('Identifiant : 1 à 60 lettres sans accent, chiffres, tirets ou underscores.')
    return texte


def lire_csv(contenu, separateur=',', decimal='.'):
    if separateur not in [',', ';', '\t'] or decimal not in ['.', ',']:
        raise ValueError('Séparateur ou décimale invalide.')
    if not contenu:
        raise ValueError('Le CSV est vide.')
    texte = contenu.decode('utf-8-sig')
    entete = next(csv.reader(io.StringIO(texte), delimiter=separateur))
    if not entete or any(not c.strip() for c in entete) or len(entete) != len(set(entete)):
        raise ValueError('En-têtes vides ou dupliqués interdits.')
    return pd.read_csv(io.StringIO(texte), sep=separateur, decimal=decimal)


def date_naive(valeur):
    date = pd.Timestamp(valeur)
    if pd.isna(date) or date.tzinfo is not None:
        raise ValueError('Dates requises sans fuseau horaire, avec la même convention dans tous les fichiers.')
    return date


def preparer(tableau, options):
    date_col = options['date_colonne']
    capteurs = options['capteurs']
    if not isinstance(capteurs, list) or not 1 <= len(capteurs) <= 20:
        raise ValueError('Choisir entre 1 et 20 capteurs.')
    noms = [c['signal'] for c in capteurs]
    if len(set(noms)) != len(noms) or any(not isinstance(n, str) or not n.strip() for n in noms):
        raise ValueError('Les noms de capteurs doivent être renseignés et uniques.')
    dates = pd.DatetimeIndex([date_naive(v) for v in tableau[date_col]])
    if dates.has_duplicates:
        raise ValueError('Horodatages dupliqués : préciser les équipements séparément.')
    if dates.empty or dates.max() - dates.min() > pd.Timedelta(days=730):
        raise ValueError('Période vide ou supérieure à deux ans : choisir un extrait.')
    mesures = pd.DataFrame(index=dates)
    for c in capteurs:
        unite = c.get('unite', '').strip()
        if not unite:
            raise ValueError('Préciser l’unité de chaque capteur, même « sans unité ».')
        v = pd.to_numeric(tableau[c['colonne']], errors='raise').to_numpy(dtype=float)
        if not np.isfinite(v).all():
            raise ValueError('Mesures absentes ou infinies : nettoyer le CSV avant analyse.')
        mesures[c['signal']] = v
    mesures = mesures.sort_index()
    # Une minute t représente [t-1 min, t[ : toutes les mesures sont passées à t.
    # Les minutes vides ne sont pas interpolées et interrompent les épisodes.
    mode = options.get('frequence', 'brut')
    if mode == 'minute':
        if not mesures.index.equals(mesures.index.floor('min')):
            raise ValueError('Le mode minute exige des dates alignées à la minute.')
        minutes = mesures
    elif mode == 'brut':
        ecart = float(options.get('intervalle_secondes', 1))
        if not math.isfinite(ecart) or not 0 < ecart <= 60:
            raise ValueError('Intervalle attendu entre mesures : de 0 à 60 secondes, strictement positif.')
        r = mesures.resample('1min', closed='left', label='right')
        minimum = max(1, math.ceil(60 / ecart * 2 / 3))
        # Ne pas accepter une minute traversée par une interruption importante.
        rupture = mesures.index.to_series().diff().dt.total_seconds().gt(3 * ecart)
        segments = rupture.cumsum()
        nsegments = segments.resample('1min', closed='left', label='right').nunique()
        minutes = r.mean().loc[(r.size() >= minimum) & (nsegments == 1)]
    else:
        raise ValueError('Fréquence inconnue.')
    if minutes.empty:
        raise ValueError('Aucune minute exploitable. Vérifier la fréquence et la couverture des mesures.')
    return minutes


def verifier_limites(c):
    bas, haut = c.get('bas'), c.get('haut')
    for v in [bas, haut]:
        if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
            raise ValueError('Limites numériques finies requises.')
    if bas is None and haut is None:
        raise ValueError('Renseigner au moins une limite par capteur.')
    if bas is not None and haut is not None and bas >= haut:
        raise ValueError('La limite basse doit être inférieure à la limite haute.')
    duree = c.get('duree_min', 15)
    if isinstance(duree, bool) or not isinstance(duree, int) or not 1 <= duree <= 1440:
        raise ValueError('Durée entière comprise entre 1 et 1440 minutes requise.')
    if not isinstance(c.get('source'), str) or not c['source'].strip():
        raise ValueError('La source du seuil est obligatoire.')


def charger(file, options):
    from csv_par_blocs import blocs_csv
    return pd.concat(blocs_csv(file, options), ignore_index=True)


@router.get('/profils')
def profils():
    from contextlib import closing
    from historique import connecter
    with closing(connecter()) as c:
        supprimes = ids_profils_supprimes(c)
    resultat = []
    if DOSSIER.exists():
        for fichier in sorted(DOSSIER.glob('*.json')):
            try:
                p = json.loads(fichier.read_text(encoding='utf-8'))
                if p['id'] not in supprimes:
                    resultat.append({'id': p['id'], 'nom': p['nom'], 'capteurs': p['capteurs']})
            except (ValueError, KeyError, OSError):
                continue
    return resultat


@router.post('/inspecter')
def inspecter(file: UploadFile = File(...), separateur: str = Form(','), decimal: str = Form('.')):
    try:
        return inspecter_csv(file, {'separateur': separateur, 'decimal': decimal})
    except (ValueError, KeyError, UnicodeError, StopIteration, pd.errors.ParserError) as e:
        raise HTTPException(400, str(e)) from e



def construire_profil(file, o):
    nom_id = identifiant(o['id'])
    verifier_profil_actif(nom_id)
    verifier_equipement_actif(str(o.get('nom', nom_id)).strip())
    mode = o['mode']
    if mode not in ['manuel', 'empirique']:
        raise ValueError('Choisir manuel ou empirique.')
    m = preparer_csv(file, o)
    capteurs = []
    if mode == 'empirique':
        if o.get('reference_confirmee') is not True:
            raise ValueError('Confirmer la période de référence et les exclusions de pannes.')
        debut, fin = date_naive(o['debut']), date_naive(o['fin'])
        if debut >= fin:
            raise ValueError('La fin exclusive doit suivre le début de référence.')
        m = m.loc[(m.index >= debut) & (m.index < fin)]
        for exclusion in o.get('exclusions', []):
            d, f = date_naive(exclusion['debut']), date_naive(exclusion['fin'])
            if d >= f:
                raise ValueError('Intervalle d’exclusion invalide.')
            m = m.loc[~((m.index >= d) & (m.index < f))]
        if len(m) < 1000:
            raise ValueError('Au moins 1000 minutes valides dans la référence après exclusions.')
    for c in o['capteurs']:
        seuil = {k: c[k] for k in ['signal', 'unite']}
        seuil['duree_min'] = c.get('duree_min', 15)
        if mode == 'manuel':
            seuil.update({k: c.get(k) for k in ['bas', 'haut', 'source']})
            if c.get('origine_limite') == 'constructeur':
                if not str(c.get('document','')).strip() or not str(c.get('page','')).strip():
                    raise ValueError('Limite constructeur : document et page obligatoires.')
                seuil.update(origine_limite='constructeur', document=c['document'], page=c['page'])
            else:
                seuil['origine_limite']='manuelle_documentee'
        else:
            seuil['origine_limite']='empirique'
            sens = c.get('sens', 'haut')
            if sens not in ['bas', 'haut', 'deux']:
                raise ValueError('Sens invalide.')
            seuil['bas'] = float(m[c['signal']].quantile(.001)) if sens in ['bas', 'deux'] else None
            seuil['haut'] = float(m[c['signal']].quantile(.999)) if sens in ['haut', 'deux'] else None
            seuil['source'] = f'Empirique, référence déclarée représentative hors pannes : {m.index.min()} à {m.index.max()}, {len(m)} minutes ; quantiles 0,1/99,9 %, tous régimes.'
        verifier_limites(seuil)
        capteurs.append(seuil)
    profil = {'id': nom_id, 'nom': str(o.get('nom', nom_id)).strip(), 'mode': mode, 'capteurs': capteurs,
              'reference': {'debut': m.index.min().isoformat(), 'fin': m.index.max().isoformat(), 'minutes': len(m)},
              'date_colonne': o['date_colonne'], 'exclusions':o.get('exclusions',[])}
    return profil


@router.post('/previsualiser')
def previsualiser(request: Request, file: UploadFile = File(...), options: str = Form(...)):
    administrateur(request)
    try:
        o=json.loads(options)
        profil=construire_profil(file,o)
        file.file.seek(0)
        mesures=preparer_csv(file,o)
        if o.get('mode')=='empirique':
            mesures=mesures.loc[(mesures.index>=date_naive(o['debut'])) & (mesures.index<date_naive(o['fin']))]
        profil['courbes']=[{'timestamp':t.isoformat(),**{signal:float(ligne[signal]) for signal in mesures.columns}} for t,ligne in mesures.tail(2000).iterrows()]
        return profil
    except (ValueError, KeyError, TypeError, UnicodeError, pd.errors.ParserError) as e:
        raise HTTPException(400, str(e)) from e


@router.post('/configurer')
def configurer(request: Request, file: UploadFile = File(...), options: str = Form(...)):
    administrateur(request)
    try:
        profil = construire_profil(file, json.loads(options))
        nom_id = profil['id']
        from interface_v2 import db, maintenant
        from contextlib import closing
        with closing(db()) as c, c:
            c.execute('BEGIN IMMEDIATE')
            verifier_non_supprime(c, profil['nom'])
            verifier_profil_disponible(c, nom_id)
            DOSSIER.mkdir(parents=True, exist_ok=True)
            # Le verrou SQL empêche une suppression pendant cette écriture.
            with (DOSSIER / (nom_id + '.json')).open('x', encoding='utf-8') as f:
                json.dump(profil, f, ensure_ascii=False, indent=2, allow_nan=False)
            c.execute('INSERT OR IGNORE INTO profils_ui VALUES(?,?,?,?)', (nom_id, 'brouillon', utilisateur(request)['nom'], maintenant()))
        from interface_v2 import auditer
        auditer(utilisateur(request),'Création profil',nom_id)
        return profil
    except FileExistsError as e:
        raise HTTPException(409, 'Identifiant déjà utilisé : choisir un nouvel identifiant de version.') from e
    except (ValueError, KeyError, TypeError, UnicodeError, pd.errors.ParserError) as e:
        raise HTTPException(400, str(e)) from e


@router.post('/analyser')
def analyser_csv(request: Request, file: UploadFile = File(...), options: str = Form(...)):
    try:
        o = json.loads(options)
        nom_id = identifiant(o['id'])
        chemin = DOSSIER / (nom_id + '.json')
        if not chemin.exists():
            raise ValueError('Profil introuvable : créer ou sélectionner un profil.')
        profil = json.loads(chemin.read_text(encoding='utf-8'))
        verifier_equipement_actif(profil['nom'])
        from interface_v2 import db
        from contextlib import closing
        with closing(db()) as c:
            verifier_profil_disponible(c, nom_id)
            meta=c.execute('SELECT statut FROM profils_ui WHERE profil_id=?',(nom_id,)).fetchone()
        if meta and meta[0]!='actif':
            raise ValueError('Ce profil est brouillon ou archivé. Activer une version pour analyser.')
        limites = {c['signal']: c for c in profil['capteurs']}
        for c in o['capteurs']:
            if c['signal'] not in limites or c['unite'] != limites[c['signal']]['unite']:
                raise ValueError('Capteur ou unité incompatible avec le profil. Aucune conversion implicite.')
        if set(limites) != {c['signal'] for c in o['capteurs']}:
            raise ValueError('Associer toutes les colonnes de capteurs du profil.')
        m = preparer_csv(file, o)
        episodes = []
        for signal, c in limites.items():
            verifier_limites(c)
            ep = episodes_hors_limite(m[signal], c['bas'], c['haut'], c['duree_min'])
            for _, ligne in ep.iterrows():
                episodes.append({'signal': signal, 'unite': c['unite'], 'sens': ligne['sens'],
                                 'debut': ligne['debut'].isoformat(), 'confirmation': ligne['confirmation'].isoformat(),
                                 'fin': ligne['fin'].isoformat(), 'duree_minutes': int(ligne['duree_minutes']),
                                 'valeur_extreme': float(ligne['valeur_extreme']), 'limite': float(ligne['limite']), 'source': c['source']})
        episodes.sort(key=lambda e: e['debut'])
        chevauchement = m.index.min() <= pd.Timestamp(profil['reference']['fin']) and m.index.max() >= pd.Timestamp(profil['reference']['debut'])
        resultat = {'equipement': profil['nom'], 'profil': nom_id, 'minutes': len(m), 'debut': m.index.min().isoformat(),
                'fin': m.index.max().isoformat(), 'episodes': episodes, 'reference_chevauchee': bool(chevauchement),
                'message': 'Dépassements de limites, sans diagnostic de panne. Un résultat vide signifie aucun dépassement assez long.',
                'statistiques': [{'signal': c['signal'], 'unite': c['unite'], 'minimum': float(m[c['signal']].min()),
                                  'maximum': float(m[c['signal']].max()), 'derniere_valeur': float(m[c['signal']].iloc[-1])} for c in o['capteurs']]}
        points = m.tail(2000)
        resultat['courbes'] = [{'timestamp': date.isoformat(), **{signal: float(ligne[signal]) for signal in limites}} for date, ligne in points.iterrows()]
        resultat['courbes_limitees'] = len(m) > 2000
        resultat['seuils_utilises'] = profil['capteurs']
        resultat['preparation'] = m.attrs.get('preparation', {})
        resultat['analyse_id'] = enregistrer(resultat, 'capteurs', file.filename or 'import.csv', profil, utilisateur(request))
        return resultat
    except (ValueError, KeyError, TypeError, UnicodeError, pd.errors.ParserError) as e:
        raise HTTPException(400, str(e)) from e
