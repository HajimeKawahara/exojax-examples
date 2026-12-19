"""Reach prior_13 from two saved roots at fixed irradiation factor 0.1.

Reproduce the nominal, prior_04, and prior_21 controls before taking eight
metallicity steps from each cold anchor. Carry only strictly converged states;
stop each path at its first failure. Physics, tolerances, and mask updates are
unchanged. These paths diagnose root existence and possible seed dependence,
not the uniqueness or differentiability required for retrieval.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from diagnose_rce_wasp18b_p8_initialization import (
    ROOT, load_saved, now, pin, prepare_accepted_column, read, require,
)
from diagnose_rce_wasp18b_p8_seed_path import parameter_path


MASK_RETRY = ROOT / 'results/rce_wasp18b_p8_mask_retry_v2.json'
FIELDS = ('temperature', 'bottom_temperature', 'convective_mask')


def follow_path(solver, seed, points, on_start, on_stage, on_step):
    """Reset the seed for each path and never carry a failed point."""
    solver.initial_state = seed
    for index, parameters in enumerate(points):
        on_start(index, parameters)
        returned = solver.run(parameters, on_stage=on_stage)
        state = returned.state
        solved = bool(state.converged) and int(state.status) == 0
        on_step(index, parameters, returned, solved)
        if not solved:
            break
        solver.initial_state = tuple(getattr(state, field) for field in FIELDS)
    return state, parameters, solved and index == len(points) - 1


def run(args, report, save):
    os.environ.setdefault('JAX_PLATFORMS', 'cuda')
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    sys.path[:0] = [str(ROOT / 'examples'), str(ROOT / 'src'), str(ROOT / 'results')]
    import jax
    import jax.numpy as jnp
    from _rce_observation import load_emission_candidate
    from _rce_wasp18b_assets import load_manifest
    from _rce_wasp18b_continuation import PreparedMaskContinuation
    from exojax.atm.rce_device import RceStatus
    import rce_wasp18b_forward as forward
    from rce_wasp18b_explicit_ckd import ExplicitCKDContext
    from rce_wasp18b_final8_prior import audit_returned, baseline_checks, column_domains, source_metadata
    from rce_wasp18b_validation import serializable

    jax.config.update('jax_enable_x64', True)
    require(jax.default_backend() == 'gpu', 'Use the GPU backend')
    accepted, original = load_saved()
    saved = read(MASK_RETRY)
    require(saved['status'] == 'complete_controlled_experiment', 'Expected the completed mask retry')
    for entry in saved['inputs']:
        require(pin(entry['path'])['sha256'] == entry['sha256'], f"Changed input: {entry['path']}")
    original_rows = {row['case']['name']: row for row in original['runs']}
    anchors = {row['case']['name']: row for row in saved['runs'] if row['case']['name'] in ('prior_04', 'prior_21')}
    require(set(anchors) == {'prior_04', 'prior_21'}, 'Missing cold anchor')
    for name, row in anchors.items():
        require(row['case'] == original_rows[name]['case'], 'Anchor parameters changed')
        require(row['state']['converged'] and row['state']['status'] == RceStatus.CONVERGED
                and row['finite_valid_returned_state'], 'Invalid saved anchor')
        require(row['case']['parameters'][1:] == original_rows['prior_13']['case']['parameters'][1:],
                'The cold paths must change metallicity alone')
    anchors['prior_00'] = original_rows['prior_00']
    jobs = [(f'{name}_control', name, name, True) for name in ('prior_00', 'prior_04', 'prior_21')]
    if not args.controls_only:
        jobs += [(f'prior_13_from_{name}', name, 'prior_13', False) for name in ('prior_04', 'prior_21')]
    context = ExplicitCKDContext()
    try:
        with context:
            runtime = forward.provenance()
            for key in ('jax', 'jaxlib', 'x64', 'exogibbs_code_sha256'):
                require(runtime[key] == accepted['runtime'][key], f'Runtime changed: {key}')
            report['provenance'] = runtime
            manifest = load_manifest(accepted['manifest']['path'])
            require(manifest.config == original['configuration'] and manifest.sha256 == original['asset_sha256'],
                    'Accepted physical inputs changed')
            observation = load_emission_candidate(read(ROOT / 'results/rce_wasp18b_final8_prior_plan.json')['observation'])
            require(observation.sha256 == original['observation_sha256'], 'Observation changed')
            column = prepare_accepted_column(manifest, observation, report)
            domains = column_domains(column, source_metadata())
            require(domains == original['domains'], 'Domains changed')
            solver = PreparedMaskContinuation(column, jnp.asarray(anchors['prior_00']['case']['parameters']),
                                               max_stages=args.max_stages)
            require(serializable(solver.solver_options) == original['solver_options'], 'Solver options changed')
            entropy_fn = jax.jit(column.entropy)
            depth_fn, flux_fn = context.bind(column.optical_depth, column), context.bind(column.fluxes, column)
            report.update(status='running', solver_options=serializable(solver.solver_options),
                          maximum_stages=args.max_stages, solve_compile_seconds=solver.compile_seconds)
            for label, anchor_name, target_name, control in jobs:
                anchor, target = anchors[anchor_name], original_rows[target_name]['case']
                points = [np.asarray(target['parameters'])] if control else parameter_path(
                    anchor['case']['parameters'], target['parameters'], args.segments)
                item = dict(label=label, role='control' if control else 'path', case=target,
                            anchor_case=anchor['case'], path_steps=[], target_reached=False)
                report['runs'].append(item)
                report['current_case'] = label

                def on_start(index, parameters):
                    report.update(current_path_index=index, current_parameters=parameters.tolist(), current_stages=[])
                    save()

                def on_stage(stage):
                    report['current_stages'].append(serializable(stage))
                    save()
                    residual = float(np.max(np.abs(stage['state']['scaled_residual'])))
                    print(f"{label} path={report['current_path_index']+1}/{len(points)} "
                          f"stage={stage['index']} {stage['status_name']} residual={residual:.6g}", flush=True)

                def on_step(index, parameters, returned, solved):
                    item['path_steps'].append(serializable(dict(index=index, parameters=parameters,
                        converged=solved, status_name=RceStatus(int(returned.state.status)).name,
                        stop_reason=returned.stop_reason, state=returned.state._asdict(), stages=returned.stages)))
                    save()

                seed = tuple(jnp.asarray(anchor['state'][field]) for field in FIELDS)
                state, parameters, reached = follow_path(solver, seed, points, on_start, on_stage, on_step)
                item.update(target_reached=reached, audit_parameters=parameters.tolist(),
                            final_audit=serializable(audit_returned(
                                column, state, jnp.asarray(parameters), domains, entropy_fn, depth_fn, flux_fn)))
                if control:
                    expected = read(accepted['baseline']['path']) if anchor_name == 'prior_00' else dict(
                        temperature_K=anchor['state']['temperature'], bottom_temperature_K=anchor['state']['bottom_temperature'],
                        state=anchor['state'], broadband_flux=anchor['broadband_flux'])
                    item['reproduction'] = baseline_checks(dict(state=serializable(state._asdict()), **item['final_audit']), expected)
                    require(reached and all(item['reproduction'].values()), f'Anchor control failed: {anchor_name}')
                report['current_stages'] = []
                save()
            paths = [row for row in report['runs'] if row['role'] == 'path']
            if len(paths) == 2 and all(row['target_reached'] for row in paths):
                states = [row['path_steps'][-1]['state'] for row in paths]
                values = [np.r_[s['temperature'], s['bottom_temperature']] for s in states]
                report['overlap_comparison'] = dict(
                    max_temperature_difference_K=float(np.max(np.abs(values[0] - values[1]))),
                    convective_masks_equal=states[0]['convective_mask'] == states[1]['convective_mask'])
            report.update(status='complete', current_case=None,
                          summary=dict(target_paths=len(paths), target_paths_reached=sum(row['target_reached'] for row in paths),
                                       prior_13_root_found=any(row['target_reached'] and row['final_audit']['finite_valid_returned_state'] for row in paths)))
    finally:
        report['execution_adapter'] = context.evidence()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--segments', type=int, default=8)
    parser.add_argument('--max-stages', type=int, default=15)
    parser.add_argument('--controls-only', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(args.segments > 0 and args.max_stages > 0, 'Use positive path and stage budgets')
    temporary = args.output.with_name(args.output.name + '.tmp')
    require(not os.path.lexists(args.output) and not os.path.lexists(temporary), 'Preserve existing outputs')
    accepted, _ = load_saved()
    report = dict(schema_version='exojax.p8-cold-path-diagnostic/1', created_utc=now(), status='preparing',
        inputs=[pin(__file__), pin(MASK_RETRY), pin(ROOT / 'continuation/diagnose_rce_wasp18b_p8_initialization.py'),
                pin(ROOT / 'continuation/diagnose_rce_wasp18b_p8_seed_path.py'),
                pin(ROOT / 'results/rce_wasp18b_final8_prior_diagnostic.json'), accepted['manifest'], accepted['baseline']],
        segments=args.segments, controls_only=args.controls_only, runs=[], current_stages=[],
        scope='Two independent fixed-irradiation paths to prior_13 after three anchor reproduction controls. No retrieval.')

    def save():
        report['updated_utc'] = now()
        with temporary.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')
        temporary.replace(args.output)

    with args.output.open('x') as stream:
        json.dump(report, stream)
    try:
        run(args, report, save)
    except BaseException as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        report['finished_utc'] = now()
        save()


if __name__ == '__main__':
    main()
