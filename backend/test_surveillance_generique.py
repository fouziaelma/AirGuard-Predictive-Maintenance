import io
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from fastapi.testclient import TestClient
import surveillance_generique as g
import historique
from interface_v2 import router as interface_router


class TestsSurveillance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ancienne_base = historique.BASE
        historique.BASE = Path(self.tmp.name) / "historique.sqlite3"
        self.ancien = g.DOSSIER
        g.DOSSIER = Path(self.tmp.name)
        app = FastAPI()
        @app.middleware('http')
        async def admin_de_test(request, call_next):
            request.state.utilisateur = {'id': 1, 'nom': 'Admin test', 'role': 'administrateur'}
            return await call_next(request)
        app.include_router(g.router)
        app.include_router(interface_router)
        self.client = TestClient(app)
        self.table = pd.DataFrame({'date': pd.date_range('2023-01-01', periods=120, freq='min').astype(str),
                                   'temp': [60.] * 40 + [95.] * 20 + [60.] * 60})
        self.options = {'id': 'pompe_v1', 'nom': 'Pompe', 'mode': 'manuel', 'date_colonne': 'date', 'frequence': 'minute',
                        'capteurs': [{'colonne': 'temp', 'signal': 'temperature', 'unite': 'C', 'bas': None, 'haut': 80,
                                      'duree_min': 15, 'source': 'Valeur fictive pour test uniquement'}]}

    def tearDown(self):
        historique.BASE = self.ancienne_base
        g.DOSSIER = self.ancien
        self.tmp.cleanup()

    def envoyer(self, route, options=None, table=None):
        data = (self.table if table is None else table).to_csv(index=False).encode()
        if route=='analyser':
            self.client.put('/interface/profils/'+self.options['id'],json={'statut':'actif'})
        return self.client.post('/capteurs/' + route, data={'options': json.dumps(options or self.options)},
                                files={'file': ('mesures.csv', data, 'text/csv')})

    def test_parcours_sans_colonnes_metropt(self):
        self.assertEqual(self.envoyer('configurer').status_code, 200)
        r = self.envoyer('analyser')
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(r.json()['episodes']), 1)
        self.assertEqual(r.json()['episodes'][0]['confirmation'], '2023-01-01T00:54:00')

    def test_unite_incompatible_et_profil_non_ecrase(self):
        self.envoyer('configurer')
        self.assertEqual(self.envoyer('configurer').status_code, 409)
        self.options['capteurs'][0]['unite'] = 'F'
        self.assertEqual(self.envoyer('analyser').status_code, 400)

    def test_absence_de_depassement_est_un_resultat_valide(self):
        self.envoyer('configurer')
        self.table['temp'] = 60.
        r = self.envoyer('analyser')
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()['episodes'], [])

    def test_trou_interrompt_confirmation(self):
        self.envoyer('configurer')
        self.table = self.table.drop(index=range(49, 52))
        self.assertEqual(self.envoyer('analyser').json()['episodes'], [])

    def test_empirique_reference_separee(self):
        t = pd.DataFrame({'date': pd.date_range('2023-01-01', periods=2000, freq='min').astype(str), 'temp': [float(n % 100) for n in range(2000)]})
        o = dict(self.options, mode='empirique', reference_confirmee=True, debut='2023-01-01', fin='2023-01-02', exclusions=[])
        o['capteurs'][0]['sens'] = 'haut'
        r = self.envoyer('configurer', o, t)
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()['reference']['minutes'], 1440)
        self.assertTrue(r.json()['capteurs'][0]['source'].startswith('Empirique'))

    def test_dates_dupliquees_refusees(self):
        self.table.loc[1, 'date'] = self.table.loc[0, 'date']
        self.assertEqual(self.envoyer('configurer').status_code, 400)

    def test_rejet_chemin_profil(self):
        self.options['id'] = '../autre'
        self.assertEqual(self.envoyer('configurer').status_code, 400)


if __name__ == '__main__':
    unittest.main()
