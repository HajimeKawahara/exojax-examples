"""Scalar design and calibration for the two native tests."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq,minimize
from scipy.special import ndtr,logsumexp
from scipy.stats import beta

ALPHA = .0016
NTEST = 250000
LEVEL = .002


def rate(hits,n=None):
    if n is None:
        hits,n = int(np.sum(hits)),len(hits)
    a = beta.ppf(.025,hits,n-hits+1) if hits else 0.
    b = beta.ppf(.975,hits+1,n-hits) if hits<n else 1.
    return dict(count=hits,n=n,estimate=hits/n,lo=a,hi=b)


def unit(x):
    return x/np.linalg.norm(x)


def center(x,name):
    return x[name+"_weight"]@np.array([x[k+"_"+name].mean(0,dtype=float) for k in x["noise"]])


def models(x):
    return str(x["pref"]),[str(x["comp"]),"omitted","null","smooth",*map(str,x["extra"])]


def directions(x):
    pref,against = models(x)
    shift = np.array([center(x,pref)-center(x,k) for k in against])
    dot = shift@shift.T
    # The projection of the origin on the convex hull gives the maximin
    # direction for equal white covariance. Evaluate it on the mixture.
    alpha = np.ones(len(against))/len(against)
    fit = minimize(lambda a:a@dot@a,alpha,jac=lambda a:2.*dot@a,method="SLSQP",
                   bounds=[(0.,1.)]*len(alpha),constraints={"type":"eq","fun":lambda a:a.sum()-1},
                   options={"ftol":1.e-12})
    assert fit.success
    a,b = unit(shift[0]),unit(shift[2])
    proposals = dict(halves=x["simple"],line=unit(x["gas"]),height=a,
                     balanced=unit(fit.x@shift))
    for i,k in enumerate(against[4:],4):
        proposals["against_"+k] = unit(shift[i])
    # Extend the search to both sides of the height / amplitude plane.
    for j in range(12):
        phi = j*np.pi/12
        proposals["angle"+str(j)]=unit(a*np.cos(phi)+b*np.sin(phi))
    result = {}
    for key,w in proposals.items():
        sign = 1 if min(shift@w)>=min(shift@(-w)) else -1
        result[key] = sign*w
    return result


@dataclass
class Scalar:
    mu: np.ndarray
    sd: np.ndarray
    weight: np.ndarray

    def cdf(self,t):
        return self.weight@ndtr((t-self.mu)/self.sd[:,None]).mean(1)

    def quantile(self,prob):
        return brentq(lambda t:self.cdf(t)-prob,self.mu.min()-12*max(self.sd),
                      self.mu.max()+12*max(self.sd))

    def critical(self,prob):
        return np.array([brentq(lambda t:ndtr((t-m)/s).mean()-prob,
                                m.min()-12*s,m.max()+12*s) for m,s in zip(self.mu,self.sd)])

    def summarize(self):
        avg = self.mu.mean(1)
        mean = self.weight@avg
        sigma = np.sqrt(self.weight@(self.sd**2+self.mu.var(1)+(avg-mean)**2))
        return dict(mean=mean,sd=sigma,q=[self.quantile(p) for p in (.025,.5,.975)],
                    conditional_means=avg.tolist(),noise_sd=self.sd.tolist(),weights=self.weight.tolist())

    def simulate(self,rng,n=NTEST):
        i = rng.choice(len(self.weight),p=self.weight,size=n)
        j = rng.integers(self.mu.shape[1],size=n)
        return self.mu[i,j]+self.sd[i]*rng.normal(size=n)

    def density(self,x):
        z = (x-self.mu)/self.sd[:,None]
        return logsumexp((np.log(self.weight)-np.log(self.sd))[:,None]-.5*z*z)-np.log(
            np.sqrt(2.*np.pi)*z.shape[1])

def projected(x,w,names):
    sd = np.array([np.linalg.norm(w@x[k+"_l"]) for k in x["noise"]])
    return {name:Scalar(np.array([x[k+"_"+name]@w for k in x["noise"]]),sd,
                        x[name+"_weight"]) for name in names}


def thresholds(x,w):
    pref,against = models(x)
    m = projected(x,w,[pref]+against)
    low = m[pref].quantile(ALPHA)
    high = max(m[k].quantile(1.-ALPHA) for k in against)
    assert low<high
    guard = min(m[pref].critical(ALPHA))
    return dict(low=low,high=high,minimum=min(m[k].cdf(low) for k in against),
                robust_min=min(m[k].cdf(guard) for k in against),
                strength=1.-m[pref].cdf(high))


def null_axes(x,w):
    pref,against = models(x)
    y = np.stack([w,x["gas"],*[center(x,k) for k in [pref]+against]],axis=1)
    q = np.linalg.svd(y,full_matrices=False)[0]
    return {key:unit(x[key]-q@(q.T@x[key])) for key in ("plus","minus")}


def scalar_trials(x,w,rng):
    pref,against = models(x)
    m = projected(x,w,[pref]+against)
    low = m[pref].quantile(ALPHA)
    high = max(m[k].quantile(1.-ALPHA) for k in against)
    # Require agreement for each of the discrete sensitivity models.
    robust_low = min(m[pref].critical(ALPHA))
    robust_high = max(max(m[k].critical(1.-ALPHA)) for k in against)
    assert robust_low<=low<high<=robust_high
    reports = {}
    for k,d in m.items():
        s = d.simulate(rng)
        reports[k] = dict(prediction=d.summarize(),reject=rate(s<=low),favor=rate(s>=high),
                          robust_reject=rate(s<=robust_low),robust_favor=rate(s>=robust_high))
    return dict(low=low,high=high,robust_low=robust_low,robust_high=robust_high,
                ppm_per_unit=2./np.abs(w@x["w"]).sum(),models=reports,
                min_power=min(reports[k]["reject"]["estimate"] for k in against),
                robust_min=min(reports[k]["robust_reject"]["estimate"] for k in against),
                false_rejection=reports[pref]["reject"])


def injection(x,rng):
    pref,_ = models(x)
    axis = unit(x["gas"])
    p = projected(x,axis,[pref,"null","smooth"])
    crit = max(max(p[k].critical(1.-ALPHA)) for k in ("null","smooth"))
    # Inject the compressed-fit line contrast into posterior null spectra.
    signal = axis@x["gas"]
    noise = p["null"].simulate(rng)
    recovery = {str(a):rate(noise+a*signal>=crit) for a in (0.,.5,1.,2.,8./signal)}
    interval = [p["null"].quantile(t) for t in (.05,.95)]
    coverage = rate((noise>=interval[0])&(noise<=interval[1]))
    return dict(critical=crit,signal=signal,ppm_per_unit=2./np.abs(axis@x["w"]).sum(),
                forecast={k:v.summarize() for k,v in p.items()},recovery=recovery,
                interval90=interval,coverage90=coverage,
                threshold80=(crit-p["null"].quantile(.2))/signal,
                positive_pass=bool(recovery[str(8./signal)]["lo"]>.95),
                negative_pass=bool(recovery["0.0"]["hi"]<LEVEL))


def control_limits(x,w):
    pref,against = models(x)
    upper,lower = {},{}
    for key,axis in null_axes(x,w).items():
        d = projected(x,axis,[pref]+against)
        lower[key]=min(min(a.critical(.0005)) for a in d.values())
        upper[key]=max(max(a.critical(.9995)) for a in d.values())
    return dict(lower=lower,upper=upper)
