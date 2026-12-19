"""Test a fixed converged nominal seed and bounded parameter continuation.

Every target starts from the same accepted nominal solution. With --segments
greater than one, carry only strictly converged states along a straight path
in [log10(metal/H), C/O, log(irradiation)]. Stop a path at its first failure.
Physics, opacity domains, active-mask updates, and tolerances are unchanged.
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


def parameter_path(anchor, target, segments):
    """Include the exact target, avoiding interpolation roundoff at the end."""
    anchor, target = np.asarray(anchor), np.asarray(target)
    return [anchor + (target - anchor) * i / segments for i in range(1, segments)] + [target.copy()]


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
    rows = {row['case']['name']: row for row in original['runs']}
    require(all(name in rows for name in args.cases), 'Unknown prior case')
    control = original['runs'][0]
    anchor_parameters = np.asarray(control['case']['parameters'])
    anchor = tuple(jnp.asarray(control['state'][field]) for field in
                   ('temperature', 'bottom_temperature', 'convective_mask'))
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
            plan = read(ROOT / 'results/rce_wasp18b_final8_prior_plan.json')
            observation = load_emission_candidate(plan['observation'])
            require(observation.sha256 == original['observation_sha256'], 'Observation changed')
            column = prepare_accepted_column(manifest, observation, report)
            domains = column_domains(column, source_metadata())
            require(domains == original['domains'], 'Domains changed')
            solver = PreparedMaskContinuation(column, jnp.asarray(anchor_parameters), max_stages=args.max_stages)
            require(serializable(solver.solver_options) == original['solver_options'], 'Solver options changed')
            entropy_fn = jax.jit(column.entropy)
            depth_fn, flux_fn = context.bind(column.optical_depth, column), context.bind(column.fluxes, column)
            report.update(status='running', anchor_case=control['case'], anchor_state=serializable(anchor),
                          solver_options=serializable(solver.solver_options), maximum_stages=args.max_stages,
                          solve_compile_seconds=solver.compile_seconds)
            order = [control['case']['name']] + [name for name in args.cases if name != control['case']['name']]
            for case_index, name in enumerate(order):
                target = rows[name]['case']
                solver.initial_state = anchor
                item = dict(case=target, path_steps=[], target_reached=False)
                report['runs'].append(item)
                report['current_case'] = name
                path = [anchor_parameters] if case_index == 0 else parameter_path(anchor_parameters, target['parameters'], args.segments)
                for index, parameters in enumerate(path):
                    report['current_stages'] = []
                    report['current_parameters'] = parameters.tolist()
                    save()

                    def on_stage(stage):
                        report['current_stages'].append(serializable(stage))
                        save()
                        residual = float(np.max(np.abs(stage['state']['scaled_residual'])))
                        print(f"{name} path={index+1}/{len(path)} stage={stage['index']} "
                              f"{stage['status_name']} residual={residual:.6g}", flush=True)

                    returned = solver.run(jnp.asarray(parameters), on_stage=on_stage)
                    state = returned.state
                    solved = bool(state.converged) and int(state.status) == RceStatus.CONVERGED
                    item['path_steps'].append(serializable(dict(
                        index=index, parameters=parameters, converged=solved,
                        status_name=RceStatus(int(state.status)).name, stop_reason=returned.stop_reason,
                        state=state._asdict(), stages=returned.stages)))
                    save()
                    if not solved:
                        break
                    if index == len(path) - 1:
                        item['target_reached'] = True
                    solver.initial_state = (state.temperature, state.bottom_temperature, state.convective_mask)
                item['final_audit'] = serializable(audit_returned(
                    column, state, jnp.asarray(parameters), domains, entropy_fn, depth_fn, flux_fn))
                if case_index == 0:
                    checked = dict(state=serializable(state._asdict()), **item['final_audit'])
                    report['baseline_reproduction'] = baseline_checks(checked, read(accepted['baseline']['path']))
                    require(all(report['baseline_reproduction'].values()), 'Nominal control failed')
                report['current_stages'] = []
                save()
            targets = report['runs'][1:]
            report.update(status='complete', current_case=None,
                summary=dict(targets=len(targets), converged=sum(r['target_reached'] for r in targets),
                             remaining=[r['case']['name'] for r in targets if not r['target_reached']]))
    finally:
        report['execution_adapter'] = context.evidence()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--cases', nargs='+', default=['prior_01', 'prior_02', 'prior_04', 'prior_10', 'prior_13', 'prior_18', 'prior_21'])
    parser.add_argument('--segments', type=int, default=1)
    parser.add_argument('--max-stages', type=int, default=15)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(args.segments > 0 and args.max_stages > 0, 'Use positive path and stage budgets')
    temporary = args.output.with_name(args.output.name + '.tmp')
    require(not os.path.lexists(args.output) and not os.path.lexists(temporary), 'Preserve existing outputs')
    accepted, _ = load_saved()
    report = dict(schema_version='exojax.p8-seed-path-diagnostic/1', created_utc=now(), status='preparing',
        inputs=[pin(__file__), pin(ROOT / 'continuation/diagnose_rce_wasp18b_p8_initialization.py'),
                pin(ROOT / 'results/rce_wasp18b_final8_prior_diagnostic.json'), accepted['manifest'], accepted['baseline']],
        segments=args.segments, runs=[], current_stages=[],
        scope='Initialization and parameter-path diagnosis only; every target independently uses the same nominal anchor.')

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
