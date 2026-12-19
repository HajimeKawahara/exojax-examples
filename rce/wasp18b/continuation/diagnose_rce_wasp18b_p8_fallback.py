"""Validate the opt-in maximum-residual fallback on the accepted P8 column.

With --smoke, reproduce three saved roots and take one iteration from each
of the two cold-path failures, comparing with the independent Cauchy probes.
Otherwise repeat both cold paths to prior_13 with the fallback enabled.
Only converged states are carried between parameter points. This does not
certify retrieval readiness or implicit derivatives.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import numpy as np

from diagnose_rce_wasp18b_p8_initialization import (
    ROOT, load_saved, now, pin, prepare_accepted_column, read, require,
)
from diagnose_rce_wasp18b_p8_cold_path import FIELDS, MASK_RETRY, follow_path
from diagnose_rce_wasp18b_p8_seed_path import parameter_path


CORE = 'src/exojax/atm/rce_device.py'
HISTORICAL_CORE_SHA256 = '494dcc6fa86a0dad0ff48ca7639c642e198e3ae5bf3f51f1caae0fde323a7390'
REVIEWED_CORE_SHA256 = 'e4cbb3f9f2f4ebd8fe3422ded8ad80a4f99ae32b84b618f0058498b62287c29f'
FROZEN = ROOT / 'results/rce_wasp18b_p8_cold_path_directions_input.json'
PROBES = ROOT / 'results/rce_wasp18b_p8_cold_path_cauchy.json'


def verify_historical_inputs(entries):
    """Allow exactly the reviewed solver revision; retain all other pins."""
    require(pin(ROOT / CORE)['sha256'] == REVIEWED_CORE_SHA256, 'Reviewed solver changed')
    for entry in entries:
        actual = (HISTORICAL_CORE_SHA256 if Path(entry['path']).resolve() == ROOT / CORE
                  else pin(entry['path'])['sha256'])
        require(actual == entry['sha256'], f"Historical input changed: {entry['path']}")


@contextmanager
def reviewed_context(report):
    import rce_wasp18b_explicit_ckd as adapter

    original = adapter.SOURCE_SHA256
    require(original[CORE] == HISTORICAL_CORE_SHA256, 'Unexpected historical solver pin')
    require(pin(ROOT / CORE)['sha256'] == REVIEWED_CORE_SHA256, 'Reviewed solver changed')
    adapter.SOURCE_SHA256 = dict(original, **{CORE: REVIEWED_CORE_SHA256})
    context = adapter.ExplicitCKDContext()
    try:
        with context:
            yield context
    finally:
        report['execution_adapter'] = context.evidence()
        adapter.SOURCE_SHA256 = original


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
    from rce_wasp18b_final8_prior import audit_returned, baseline_checks, column_domains, source_metadata
    from rce_wasp18b_validation import serializable

    jax.config.update('jax_enable_x64', True)
    require(jax.default_backend() == 'gpu', 'Use the GPU backend')
    accepted, original = load_saved()
    frozen, probes, saved = read(FROZEN), read(PROBES), read(MASK_RETRY)
    require(frozen['status'] == probes['status'] == 'complete', 'Incomplete diagnostic input')
    require(saved['status'] == 'complete_controlled_experiment', 'Incomplete mask retry')
    verify_historical_inputs(frozen['inputs'] + probes['inputs'] + saved['inputs'])
    rows = {row['case']['name']: row for row in original['runs']}
    anchors = {row['case']['name']: row for row in saved['runs']
               if row['case']['name'] in ('prior_04', 'prior_21')}
    anchors['prior_00'] = rows['prior_00']
    for name, anchor in anchors.items():
        require(anchor['case'] == rows[name]['case'] and anchor['state']['converged']
                and anchor['state']['status'] == 0, f'Invalid saved anchor: {name}')
    jobs = [(name + '_control', anchor, [anchor['case']['parameters']], 'control')
            for name, anchor in anchors.items()]
    if args.smoke:
        jobs += [(row['case']['name'], row, [row['case']['parameters']], 'probe')
                 for row in frozen['runs'] if row['role'] == 'failed']
    else:
        target = rows['prior_13']['case']['parameters']
        for name in ('prior_04', 'prior_21'):
            require(anchors[name]['case']['parameters'][1:] == target[1:], 'Irradiation changed')
            jobs.append(('prior_13_from_' + name, anchors[name],
                         parameter_path(anchors[name]['case']['parameters'], target, args.segments), 'path'))

    with reviewed_context(report) as context:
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
        column.solver_options['max_residual_fallback'] = True
        solver = PreparedMaskContinuation(column, jnp.asarray(manifest.config['parameters']),
            newton_steps_per_stage=1 if args.smoke else 10, max_stages=1 if args.smoke else args.max_stages)
        expected = dict(original['solver_options'], max_residual_fallback=True)
        if args.smoke:
            expected['max_iterations'] = 1
        require(serializable(solver.solver_options) == expected, 'Unexpected solver options')
        entropy_fn = jax.jit(column.entropy)
        depth_fn, flux_fn = context.bind(column.optical_depth, column), context.bind(column.fluxes, column)
        report.update(status='running', solver_options=serializable(solver.solver_options),
                      maximum_stages=solver.max_stages, solve_compile_seconds=solver.compile_seconds)
        for label, anchor, points, role in jobs:
            points = [np.asarray(p, dtype=float) for p in points]
            item = dict(label=label, role=role, target_parameters=points[-1].tolist(),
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
                print(f"{label} path={report['current_path_index']+1}/{len(points)} stage={stage['index']} "
                      f"{stage['status_name']} residual={residual:.9g}", flush=True)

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
            if role == 'control':
                baseline = read(accepted['baseline']['path']) if anchor['case']['name'] == 'prior_00' else dict(
                    temperature_K=anchor['state']['temperature'], bottom_temperature_K=anchor['state']['bottom_temperature'],
                    state=anchor['state'], broadband_flux=anchor['broadband_flux'])
                item['reproduction'] = baseline_checks(dict(state=serializable(state._asdict()), **item['final_audit']), baseline)
                require(reached and all(item['reproduction'].values()), f'Anchor control failed: {label}')
            elif role == 'probe':
                reference = next(c for c in probes['cases'] if c['case'] == anchor['case'])
                direction = next(c for c in reference['candidates'] if c['method'] == 'max_residual_cauchy')
                trial = next(t for t in direction['trials'] if t.get('passes_original_armijo'))
                norm = float(np.max(np.abs(state.scaled_residual)))
                nodes = np.r_[state.temperature, state.bottom_temperature]
                matches = bool(np.allclose(nodes, trial['temperature_K'], rtol=1e-11, atol=1e-6)
                               and np.isclose(norm, trial['max_scaled_residual'], rtol=1e-6, atol=0.01))
                item['one_step_check'] = dict(matches_independent_probe=matches,
                    fractional_norm_decrease=1 - norm / np.max(np.abs(anchor['state']['scaled_residual'])),
                    expected_backtracks=25 + trial['backtrack_index'])
                require(matches and state.iterations == 1 and state.backtracks == 25 + trial['backtrack_index']
                        and state.status == RceStatus.MAX_ITERATIONS and not state.converged
                        and item['final_audit']['finite_valid_returned_state'], 'One-step fallback mismatch')
            report['current_stages'] = []
            save()
        paths = [row for row in report['runs'] if row['role'] == 'path']
        if len(paths) == 2 and all(row['target_reached'] for row in paths):
            states = [row['path_steps'][-1]['state'] for row in paths]
            values = [np.r_[s['temperature'], s['bottom_temperature']] for s in states]
            report['overlap_comparison'] = dict(
                max_temperature_difference_K=float(np.max(np.abs(values[0] - values[1]))),
                convective_masks_equal=states[0]['convective_mask'] == states[1]['convective_mask'])
        report.update(status='complete', current_case=None, summary=dict(
            target_paths=len(paths), target_paths_reached=sum(row['target_reached'] for row in paths),
            prior_13_root_found=any(row['target_reached'] and row['final_audit']['finite_valid_returned_state'] for row in paths)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--segments', type=int, default=8)
    parser.add_argument('--max-stages', type=int, default=15)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(args.segments > 0 and args.max_stages > 0, 'Use positive path and stage budgets')
    temporary = args.output.with_name(args.output.name + '.tmp')
    require(not os.path.lexists(args.output) and not os.path.lexists(temporary), 'Preserve existing outputs')
    accepted, _ = load_saved()
    report = dict(schema_version='exojax.p8-fallback-diagnostic/1', created_utc=now(), status='preparing',
        inputs=[pin(__file__), pin(ROOT / CORE), pin(FROZEN), pin(PROBES), accepted['manifest'], accepted['baseline'],
                pin(ROOT / 'results/rce_wasp18b_final8_prior.py')],
        solver_revision=dict(historical_sha256=HISTORICAL_CORE_SHA256, reviewed_sha256=REVIEWED_CORE_SHA256,
                             max_residual_fallback=True, stagnation_rtol=1e-4, maximum_log_temperature_step=0.05),
        smoke=args.smoke, segments=args.segments, runs=[], current_stages=[],
        scope='Opt-in solver direction change with accepted physics and tolerances. No retrieval.')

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
