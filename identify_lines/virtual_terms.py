"""Test rotational interpolation when the tight sample stops below the target J."""

import pandas as pd

from term_checks import estimate, levels


def predict():
    d = levels()
    targets = [282830,289313,307804,227978]
    d.loc[targets,"held"] = True
    truth = d.tight & ~d.held & (d.J>=12)
    for limit in (.02,.05):
        d["tight"] = (d.factor>0)&(d.factor*d.unc<=limit)&(d.n>=2)
        for fixed in ("Ka","Kc"):
            for row in estimate(d,fixed):
                level = row["level"]
                if truth[level] or level in targets:
                    yield dict(**row,limit=limit,control=truth[level],J=d.J[level],
                               w24=d.delta[level],error=row["delta"]-d.delta[level])


if __name__=="__main__":
    result = pd.DataFrame(predict())
    result.to_csv("virtual_terms.csv",index=False,float_format="%.10g")
    print(result[~result.control].drop(columns="neighbors").round(5).to_string(index=False))
    x = result[result.control & (result.scatter<.03)]
    print(x.groupby(["limit","fixed","source"]).error.apply(lambda a:abs(a).quantile(.9)))
