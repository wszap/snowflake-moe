import unittest

import torch

from simulate_wholecell import build_model, simulate
from paperplane_moe.wholecell.compose_kinetics import ComposedKineticParameters


class WholeCellTests(unittest.TestCase):
    def test_daughter_accounting_and_composition(self):
        reference = simulate(180.)
        composed = simulate(180., composed=True)
        for run in (reference, composed):
            self.assertTrue(run['ok'], run['conservation'])
            self.assertEqual(run['divisions'], 1)
            self.assertTrue(all(v >= 0 for v in run['final_amounts_fmol'].values()))
        for name, amount in reference['final_amounts_fmol'].items():
            self.assertAlmostEqual(composed['final_amounts_fmol'][name], amount, places=13)

    def test_nonzero_expert_delta_changes_network_rate(self):
        state, network, _ = build_model()
        names = ['assembly.vmax_fmol_s']
        rate = network.rates(state)['assembly']
        adapter = ComposedKineticParameters(names, network.parameter_vector(names), 1, 2)
        with torch.no_grad():
            adapter.expert_delta[0, 0] = 1.
        result = adapter.apply_single(network, torch.zeros(1))
        self.assertAlmostEqual(sum(result['wiring']), 1.)
        self.assertGreater(network.rates(state)['assembly'], rate)

    def test_missing_phosphate_stops_atp_production(self):
        state, network, _ = build_model()
        state.compartments['cytosol'].amounts_fmol['Pi'] = 0.
        self.assertEqual(network.rates(state)['oxidative_phosphorylation'], 0.)

    def test_rejects_invalid_composition_atomically(self):
        _, network, _ = build_model()
        names = ['assembly.vmax_fmol_s', 'assembly.km_feed']
        before = network.parameter_vector(names)
        with self.assertRaises(ValueError):
            network.set_parameter_vector(names, [3., float('nan')])
        self.assertEqual(before, network.parameter_vector(names))
