"""Read separate ExoAtom sources and keep their original level indices."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from exojax.database.exoatom.api import AdbExoAtom
from exojax.utils.zsol import AAG21


def abundance(symbol):
    # Twice the solar inventory, all neutral, with 1.7 H nuclei per gas particle.
    # Cs has only a meteoritic value in the bundled table.
    if symbol == "H":
        return 1.
    value = AAG21[symbol][0]
    if symbol=="Cs":
        value = AAG21["Cs"][2]+AAG21["Si"][0]-AAG21["Si"][2]
    assert np.isfinite(value)
    return 3.4*10.**(value-12)


def run(name,source):
    rows,lines = [],[]
    for f in sorted(Path("data/atom").glob(f"**/{source}/*.adef.json")):
        folder = f.parent
        if f.name == "S__NIST.adef.json":
            # In this release the I12 lower ID touches the ES10.4 A field.
            folder = Path("spaced/S/NIST")
            folder.mkdir(parents=True,exist_ok=True)
            trans = folder/"S__NIST.trans"
            for path in f.parent.iterdir():
                if path.name!=trans.name and not (folder/path.name).exists():
                    (folder/path.name).hardlink_to(path)
                if path.name!=trans.name:
                    assert path.samefile(folder/path.name)
            rows_in = (f.parent/trans.name).read_text().splitlines()
            fields = [(s[:12],s[12:24],s[24:34],s[34:]) for s in rows_in]
            assert len(fields)==913 and all(int(u)>0 and int(l)>0 and float(a)>0
                                            and float(n)>0 for u,l,a,n in fields)
            trans.write_text("".join(" ".join(row)+"\n" for row in fields))
        d = AdbExoAtom(folder,[4040.,6900.],gpu_transfer=False,download=False,Tref=1500.)
        a = d.species.split("_")[0]
        n = len(d.nu_lines)
        table = pd.DataFrame(dict(species=d.species,source=source,nu=d.nu_lines,
                    A=d._A,u=d._i_upper,l=d._i_lower,el=d._elower,g=d._gupper,
                    mass=d.mass,vmr=abundance(a),delta=d.nu_lines-(d._eupper-d._elower)))
        for temp in (1000,1500,2000):
            table[f"S{temp}"] = np.asarray(d.line_strength(float(temp)))
        np.testing.assert_allclose(table.S1500,d.Sij0,rtol=1.e-9,atol=1.e-280)
        assert np.isfinite(table[["S1000","S1500","S2000"]]).all().all()
        if n:
            lines.append(table)
        rows.append(dict(atom=a,source=source,n=n,max_difference=table.delta.abs().max(),
                         vmr=abundance(a),strongest=table.S1500.max()))
        print(a,n,flush=True)
    pd.DataFrame(rows).to_csv(name+"_coverage.csv",index=False,float_format="%.9g")
    d = pd.concat(lines,ignore_index=True)
    np.savez(name+".npz",**{k:x.to_numpy(dtype=str if x.dtype==object else None)
                           for k,x in d.items()})
    targets = pd.read_csv("mceg/evidence/open.csv").target
    nearby = []
    for t in targets:
        v = 299792.458*np.log(1.e4/t/d.nu)
        nearby.append(d.assign(target=t,v=v)[abs(v)<65])
    pd.concat(nearby).to_csv(name+"_near.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    run(*sys.argv[1:])
