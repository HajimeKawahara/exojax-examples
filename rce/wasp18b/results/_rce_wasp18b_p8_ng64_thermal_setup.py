"""Install the certified source's complete Ng64 tables for thermal diagnostics."""

from contextlib import contextmanager
from copy import copy
from dataclasses import replace

import numpy as np

import diagnose_rce_wasp18b_p8_cell_source_ng64 as opacity
from _rce_wasp18b_p8_check import prepared as native_prepared
from diagnose_rce_wasp18b_p8_initialization import pin, read, require


def validate(entry, source):
    require(entry['driver'] == pin(__file__) and entry['opacity_driver'] == pin(opacity.__file__)
            and entry['restored'] and source['opacity_refinement']['mode'] == 'ng64'
            and entry['table_reports'] == source['opacity_refinement']['table_reports']
            and entry['replacements'] == source['opacity_refinement']['replacements'],
            'Changed or unrestored thermal opacity installation')
    for receipt, row in zip(entry['table_reports'],entry['replacements'],strict=True):
        require(pin(receipt['path']) == receipt, 'Changed source opacity metadata')
        name, metadata = opacity.table(receipt['path'])
        require(name == row['species'] and metadata['files']['ckd.npz'] == row['coefficients'],
                'Changed complete thermal opacity table')


@contextmanager
def prepared(report):
    import jax.numpy as jnp
    from exojax.opacity.ckd.mixing import validate_ckd_mixture_tables

    source = read(report['source_report']['path'])
    require(source['opacity_refinement']['mode'] == 'ng64'
            and source['opacity_refinement']['all_species_refined'], 'Require the certified complete Ng64 model')
    entry = dict(driver=pin(__file__),opacity_driver=pin(opacity.__file__),
        table_reports=source['opacity_refinement']['table_reports'],replacements=[],restored=False)
    report['thermal_opacity_installation'] = entry
    with native_prepared(report) as setup:
        base = setup[0]; original = base.ckd; replacements = {}
        try:
            for receipt in entry['table_reports']:
                require(pin(receipt['path']) == receipt, 'Changed source opacity metadata')
                name, metadata = opacity.table(receipt['path'])
                require(name in original and name not in replacements, 'Duplicate or unknown opacity species')
                old = original[name].ckd_info
                with np.load(metadata['files']['ckd.npz']['path'],allow_pickle=False) as data:
                    fields = {key:data[key] for key in
                        ('T_grid','P_grid','ggrid','weights','nu_bands','band_edges','log_kggrid')}
                require(all(np.array_equal(fields[key],getattr(old,key)) for key in
                            ('T_grid','P_grid','nu_bands','band_edges'))
                        and fields['log_kggrid'].shape == (16,32,64,5522)
                        and fields['ggrid'].shape == fields['weights'].shape == (64,)
                        and np.all(np.isfinite(fields['log_kggrid'])), 'Changed thermal opacity geometry')
                opa = copy(original[name])
                opa.ckd_info = replace(old,**{key:jnp.asarray(value) for key,value in fields.items()})
                opa.Ng,opa.nu_bands,opa.band_edges = 64,opa.ckd_info.nu_bands,opa.ckd_info.band_edges
                opa._expected_base_meta = dict(numerical_refinement=receipt,selected_mode='ng64')
                replacements[name] = opa
                entry['replacements'].append(dict(species=name,axis='ng64',source=receipt,
                    coefficients=metadata['files']['ckd.npz'],baseline_thermodynamic_coordinates_exact=True,
                    temperature_grid_K=fields['T_grid'].tolist(),pressure_grid_bar=fields['P_grid'].tolist(),
                    shape=list(fields['log_kggrid'].shape)))
            require(tuple(replacements) == tuple(original) and set(replacements) == opacity.SPECIES
                    and entry['replacements'] == source['opacity_refinement']['replacements'],
                    'Changed the source inventory, species order, or coefficient identity')
            validate_ckd_mixture_tables(replacements.values())
            base.ckd = replacements
            yield setup
        finally:
            base.ckd = original
            entry['restored'] = base.ckd is original
