"""Reconverge a certified 242-layer initializer with cellwise thermal sources.

Keep the opacity, thermodynamics, complementarity solver and acceptance.
This explicitly changes the finite-grid thermal source reconstruction.
Check full-model JVPs before accepting the first nonlinear correction.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np

import _rce_wasp18b_p8_cell_source as cell
import diagnose_rce_wasp18b_p8_seeded_opacity as parent
from _rce_wasp18b_p8_check import execute
from diagnose_rce_wasp18b_p8_initialization import pin, read, require


@contextmanager
def configured(report, check_derivatives=False):
    import _rce_broadband as broadband
    import _rce_wasp18b as physical
    import _rce_wasp18b_p8_banded_sequential_jacobian as factored
    old = broadband.absorption_fluxes, physical.absorption_fluxes, factored.prepare_local_jacobian
    entry = dict(driver=pin(__file__), helper=pin(cell.__file__), restored=False,
                 finite_grid_thermal_reconstruction_changed=True, original_shared_source_equations=False,
                 complete_jvp_checks=[], limiter_smoothness_certified=False)
    report['cell_source_reconstruction'] = entry

    def prepare(column, context, parameters, **options):
        import jax
        import jax.numpy as jnp
        evaluate = old[2](column, context, parameters, **options)

        def quantities(values):
            t = jnp.exp(values)
            state = column.evaluate(t[:-1], t[-1], jnp.asarray(parameters))
            return jnp.r_[state.net_flux-column.internal_flux, state.stability_excess], state.physics_valid

        direct = context.bind(lambda v, d: jax.jvp(quantities, (v,), (d,), has_aux=True), column)

        def checked(values, **kwargs):
            result = evaluate(values, **kwargs)
            if not entry['complete_jvp_checks']:
                q, matrix, _ = result
                front = int(np.argmin(np.diff(np.asarray(values))))
                directions = (np.random.default_rng(904).normal(size=len(values)),
                              (-1.)**np.arange(len(values)),
                              np.eye(len(values))[front], np.eye(len(values))[-1])
                for direction in directions:
                    actual, tangent, valid = jax.block_until_ready(direct(values, jnp.asarray(direction)))
                    scale = np.maximum(np.sum(abs(matrix), axis=1)*np.max(abs(direction)), 1.)
                    error = float(np.max(abs(np.asarray(tangent)-matrix@direction)/scale))
                    primal = float(np.max(abs(np.asarray(actual)-q)))
                    entry['complete_jvp_checks'].append(dict(maximum_scaled_tangent_error=error,
                        maximum_primal_error=primal, passed=bool(valid) and error < 1.e-10 and primal < 1.e-3))
                require(all(row['passed'] for row in entry['complete_jvp_checks']),
                        'Changed-source complete-model derivative check failed')
            return result

        return checked

    broadband.absorption_fluxes = physical.absorption_fluxes = cell.absorption_fluxes
    if check_derivatives:
        factored.prepare_local_jacobian = prepare
    try:
        yield
    finally:
        broadband.absorption_fluxes, physical.absorption_fluxes, factored.prepare_local_jacobian = old
        entry['restored'] = all(a is b for a, b in zip(old,
            (broadband.absorption_fluxes, physical.absorption_fluxes, factored.prepare_local_jacobian), strict=True))


def self_check():
    import check_rce_wasp18b_p8_local_jacobian as derivative
    for exceptional in (False, True):
        report = {}
        try:
            with configured(report):
                if exceptional:
                    raise RuntimeError('Intentional cell-source restoration control')
                checks = derivative.toy()
        except RuntimeError as error:
            require(str(error) == 'Intentional cell-source restoration control', 'Unexpected control failure')
        require(report['cell_source_reconstruction']['restored'], 'Cell-source bindings did not restore')
    return dict(passed=True, normal_and_exception_restoration=True,
                synthetic_derivatives=checks, inputs=[pin(__file__), pin(cell.__file__)])


def validate_control(path, rerun=False):
    checked = read(path)
    require(checked['passed'] and checked['normal_and_exception_restoration']
            and checked['inputs'] == [pin(__file__), pin(cell.__file__)]
            and checked['synthetic_derivatives']['passed'], 'Changed reconstruction execution control')
    for item in checked['synthetic_derivatives']['inputs']:
        require(pin(item['path']) == item, 'Changed synthetic derivative input')
    require(all(row['passed'] for row in checked['synthetic_derivatives']['checks']),
            'A synthetic derivative control did not pass')
    if rerun:
        actual = self_check()
        require(actual['passed'] and actual['normal_and_exception_restoration']
                and actual['inputs'] == checked['inputs']
                and actual['synthetic_derivatives']['inputs'] == checked['synthetic_derivatives']['inputs'],
                'Source execution control did not reproduce')


def run(args, report, save):
    validate_control(args.execution_check)
    checked = read(args.reconstruction_check)
    require(checked['passed'] and pin(cell.__file__) in checked['inputs'], 'Require the analytic reconstruction control')
    for item in checked['inputs']:
        require(pin(item['path']) == item, 'Changed analytic source control')
    require(args.opacity_mode == 'native_control', 'Keep original opacity in the first source experiment')
    report['cell_source_controls'] = dict(execution=pin(args.execution_check), analytic=pin(args.reconstruction_check))
    with configured(report, check_derivatives=True):
        parent.run(args, report, save)
    report.update(original_shared_source_equilibrium_verified=False,
                  cell_source_equilibrium_verified=report.get('equilibrium_verified', False))


def audit(path):
    saved = read(path)
    entry = saved['cell_source_reconstruction']
    require(entry['restored'] and entry['driver'] == pin(__file__) and entry['helper'] == pin(cell.__file__)
            and entry['finite_grid_thermal_reconstruction_changed'] and not entry['original_shared_source_equations'],
            'Changed or unrestored source reconstruction')
    controls = saved['cell_source_controls']
    for item in controls.values():
        require(pin(item['path']) == item, 'Changed source controls')
    validate_control(controls['execution']['path'], rerun=True)
    if any('linearization' in row for row in saved.get('iterations', [])):
        require(len(entry['complete_jvp_checks']) == 4 and all(row['passed'] for row in entry['complete_jvp_checks']),
                'Missing changed-source full-model derivative controls')
    with configured({}):
        result = parent.audit(path)
    result.update(inputs=[pin(__file__), pin(cell.__file__), *controls.values(), *result['inputs']],
        original_shared_source_equilibrium_verified=False,
        cell_source_equilibrium_verified=result['equilibrium_verified'],
        cell_source_reconstruction_verified=True, limiter_smoothness_certified=False)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--self-check', action='store_true')
    parser.add_argument('--audit', type=Path)
    names = ('source-report', 'seed-report', 'seed-audit', 'jacobian-check', 'mixing-check',
             'banded-check', 'small-check', 'real-check', 'domain-check', 'initializer-check',
             'execution-check', 'reconstruction-check')
    for name in names:
        parser.add_argument('--'+name, type=Path)
    parser.add_argument('--tables', type=Path, nargs='+')
    parser.add_argument('--opacity-mode', choices=['native_control'])
    parser.add_argument('--iterations', type=int, default=12)
    parser.add_argument('--max-seconds', type=float, default=10800.)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.audit or args.self_check:
        result = audit(args.audit) if args.audit else self_check()
        with args.output.open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    else:
        paths = [getattr(args, name.replace('-', '_')) for name in names]
        require(all(paths) and args.tables and args.opacity_mode and 1 <= args.iterations <= 12
                and 0 < args.max_seconds <= 10800., 'Use a bounded source-reconstruction experiment')
        args.layers, args.initial_matrix_report = 242, None
        execute(args, 'exojax.p8-balanced-ncp-grid/1', run, [__file__, cell.__file__, *paths, *args.tables])
