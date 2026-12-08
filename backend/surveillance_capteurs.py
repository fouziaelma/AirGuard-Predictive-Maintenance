"""Épisodes consécutifs hors limites : moteur utilisé par les profils de seuils."""
import pandas as pd


def episodes_hors_limite(serie, bas=None, haut=None, duree_min=15):
    """Suites d'au moins `duree_min` minutes consécutives hors de [bas ; haut]."""
    if not isinstance(serie.index, pd.DatetimeIndex) or serie.index.hasnans or serie.index.has_duplicates:
        raise ValueError("Dates invalides ou dupliquées.")
    if not serie.index.is_monotonic_increasing or not serie.index.equals(serie.index.floor("min")):
        raise ValueError("Les mesures doivent être triées et alignées à la minute.")
    if isinstance(duree_min, bool) or not isinstance(duree_min, int) or duree_min < 1:
        raise ValueError("La durée doit être un entier positif.")
    import math
    for limite in (bas, haut):
        if limite is not None and (isinstance(limite, bool) or not isinstance(limite, (int, float)) or not math.isfinite(limite)):
            raise ValueError("Les limites doivent être numériques et finies.")
    if bas is not None and haut is not None and bas >= haut:
        raise ValueError("La limite basse doit être inférieure à la limite haute.")
    s = pd.to_numeric(serie, errors="raise")
    if s.isin([float("inf"), -float("inf")]).any():
        raise ValueError("Mesures infinies interdites.")
    s = s.dropna()
    sortie = []
    for sens, limite in (("trop bas", bas), ("trop haut", haut)):
        if limite is None:
            continue
        hors = (s < limite) if sens == "trop bas" else (s > limite)
        continu = s.index.to_series().diff() == pd.Timedelta(minutes=1)
        debut = hors & (~hors.shift(1, fill_value=False) | ~continu)
        ident = debut.cumsum()
        if not hors.any():
            continue
        dates = s.index.to_series()
        ep = dates[hors].groupby(ident[hors]).agg(debut="min", fin="max", duree_minutes="size")
        ep["valeur_extreme"] = (s[hors].groupby(ident[hors]).min() if sens == "trop bas"
                                else s[hors].groupby(ident[hors]).max())
        ep = ep[ep["duree_minutes"] >= duree_min].copy()
        ep["confirmation"] = ep["debut"] + pd.Timedelta(minutes=duree_min - 1)
        ep["sens"], ep["limite"] = sens, limite
        sortie.append(ep)
    return pd.concat(sortie).reset_index(drop=True) if sortie else pd.DataFrame()
