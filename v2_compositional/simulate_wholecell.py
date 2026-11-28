"""Run a closed, abstract cell model using illustrative quantities and rates."""
import argparse
import json
import math
from time import perf_counter

from paperplane_moe.wholecell import (
    Species, CompartmentState, WholeCellState, Reaction, ReactionNetwork,
    MultiSubstrateSaturationLaw, PositivityPreservingIntegrator, GrowthDivision,
    audit_wholecell,
)
from paperplane_moe.wholecell.transport import passive_transport
from paperplane_moe.wholecell.energetics import atp_maintenance, oxidative_phosphorylation
from paperplane_moe.wholecell.gene_expression import (
    transcription, translation, dna_replication, mrna_decay, protein_decay,
)
from paperplane_moe.wholecell.validation import conservation_report


def build_model():
    # These are accounting groups. Molecular formulas and rate constants
    # would need independent experimental calibration for a particular cell.
    groups = {
        'feed': {'material': 1}, 'biomass': {'material': 1},
        'ATP': {'adenylate': 1, 'P': 3}, 'ADP': {'adenylate': 1, 'P': 2},
        'AMP': {'adenylate': 1, 'P': 1}, 'Pi': {'P': 1},
        'NAD': {'cofactor': 1}, 'NADH': {'cofactor': 1}, 'O2': {},
        'amino_acid': {'peptide_unit': 1}, 'protein_unit': {'peptide_unit': 1},
        'nucleotide': {'rna_unit': 1}, 'mRNA_unit': {'rna_unit': 1},
        'dNTP': {'dna_unit': 1}, 'DNA_unit': {'dna_unit': 1},
    }
    charges = {'ATP': -4, 'ADP': -3, 'AMP': -2, 'Pi': -1}
    species = {k: Species(k, charges.get(k, 0), v) for k, v in groups.items()}
    cyt = CompartmentState('cytosol', 1., {k: .001 for k in species})
    medium = CompartmentState('medium', 10., {'feed': .02, 'O2': .002})
    state = WholeCellState(species, {'cytosol': cyt, 'medium': medium})
    c = lambda name: ('cytosol', name)
    growth_rx = Reaction('assembly', {c('feed'): -1, c('biomass'): 1,
        c('ATP'): -1, c('ADP'): 1, c('Pi'): 1},
        MultiSubstrateSaturationLaw({c('feed'): 'km_feed', c('ATP'): 'km_atp'}),
        {'vmax_fmol_s': .00002, 'km_feed': .1, 'km_atp': .1})
    network = ReactionNetwork([passive_transport('feed_exchange', 'feed'),
        passive_transport('oxygen_exchange', 'O2'), growth_rx, atp_maintenance(),
        oxidative_phosphorylation(), transcription(), mrna_decay(), translation(),
        protein_decay(), dna_replication()])
    return state, network, GrowthDivision(c('biomass'), cyt.amount('biomass'), cyt.volume_fL)


def simulate(seconds=60., dt=.1, composed=False):
    if not all(math.isfinite(x) and x > 0 for x in (seconds, dt)):
        raise ValueError('seconds and dt must be finite and positive')
    state, network, growth = build_model()
    initial = state.copy()
    initial_check = audit_wholecell(state, network)
    if not initial_check['ok']:
        raise ValueError(initial_check['errors'])
    adapter = None
    if composed:
        from paperplane_moe.wholecell.compose_kinetics import ComposedKineticParameters, state_features
        names = ['assembly.vmax_fmol_s', 'assembly.km_feed']
        inputs = [('cytosol', 'ATP'), ('cytosol', 'feed')]
        adapter = ComposedKineticParameters(names, network.parameter_vector(names), 4)
    solver = PositivityPreservingIntegrator(dt)
    steps = 0
    started = perf_counter()
    while seconds - state.time_s > max(1e-14, seconds * 1e-14):
        if adapter is not None:
            adapter.apply_single(network, state_features(state, inputs))
        steps += solver.advance(network, state, min(dt, seconds-state.time_s)).substeps
        growth.update_volume(state)
        growth.maybe_divide(state)
    wall = perf_counter() - started
    check = conservation_report(initial, state)
    final_check = audit_wholecell(state, network)
    cyt = state.compartments['cytosol']
    return dict(ok=check['ok'] and final_check['ok'], mode='composed' if composed else 'reference',
                species=len(state.species), reactions=len(network.reactions), seconds=state.time_s,
                divisions=state.generation, volume_fL=cyt.volume_fL, ATP_mM=cyt.concentration_mM('ATP'),
                final_amounts_fmol=cyt.amounts_fmol, conservation=check, steps=steps, loop_wall_s=wall)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds', type=float, default=60.)
    parser.add_argument('--dt', type=float, default=.1)
    parser.add_argument('--composed', action='store_true', help='enable zero-offset expert baseline')
    args = parser.parse_args()
    result = simulate(args.seconds, args.dt, args.composed)
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if result['ok'] else 1)
