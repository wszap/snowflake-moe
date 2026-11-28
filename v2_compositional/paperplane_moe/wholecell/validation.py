"""Scientific hard gates for the minimal whole-cell foundation."""
from __future__ import annotations

from typing import Iterable

from .energetics import adenylate_energy_charge, redox_ratio
from .network import ReactionNetwork
from .state import WholeCellState


def conservation_report(before: WholeCellState, after: WholeCellState,
                        tolerance: float = 1e-9) -> dict:
    names = sorted(set(before.declared_moieties()) | set(after.declared_moieties()))
    moieties = {}
    errors = []
    for name in names:
        initial = before.total_moiety(name)
        final = after.total_moiety(name)
        delta = final - initial
        scale = max(abs(initial), abs(final), 1e-15)
        relative = delta / scale
        moieties[name] = {
            "initial_fmol_equivalent": initial,
            "final_fmol_equivalent": final,
            "delta_fmol_equivalent": delta,
            "relative_delta": relative,
        }
        if abs(relative) > tolerance:
            errors.append(f"moiety {name} drifted by {relative:+.3e}")
    charge_initial = before.total_charge_fmol_equivalent()
    charge_final = after.total_charge_fmol_equivalent()
    charge_scale = max(abs(charge_initial), abs(charge_final), 1e-15)
    charge_relative = (charge_final - charge_initial) / charge_scale
    if abs(charge_relative) > tolerance:
        errors.append(f"charge drifted by {charge_relative:+.3e}")
    return {
        "ok": not errors,
        "moieties": moieties,
        "charge": {
            "initial_fmol_equivalent": charge_initial,
            "final_fmol_equivalent": charge_final,
            "relative_delta": charge_relative,
        },
        "errors": errors,
    }


def audit_wholecell(state: WholeCellState, network: ReactionNetwork,
                    required_processes: Iterable[str] = ()) -> dict:
    state_errors = state.validate()
    network_errors = network.validate(state, require_balanced=True)
    reaction_ids = {reaction.reaction_id for reaction in network.reactions}
    missing = sorted(set(required_processes) - reaction_ids)
    energy_charge = adenylate_energy_charge(state)
    redox = redox_ratio(state)
    errors = state_errors + network_errors
    if missing:
        errors.append("missing required processes: " + ", ".join(missing))
    if energy_charge is None or not 0.0 <= energy_charge <= 1.0:
        errors.append("adenylate energy charge is unavailable or outside [0, 1]")
    if redox is None or redox < 0.0:
        errors.append("NADH/NAD redox ratio is unavailable")
    return {
        "ok": not errors,
        "state_errors": state_errors,
        "network_errors": network_errors,
        "missing_processes": missing,
        "reaction_count": len(network.reactions),
        "species_count": len(state.species),
        "compartment_count": len(state.compartments),
        "declared_moieties": list(state.declared_moieties()),
        "adenylate_energy_charge": energy_charge,
        "redox_ratio": redox,
        "errors": errors,
        "scope_warning": (
            "This proves only the declared coarse moieties and charge. "
            "It is not an atom-complete or genome-complete cell."
        ),
    }
