"""Predeclared finite search spaces. Ordering breaks remaining ties."""
import json

SEEDS = (42, 7, 19)
FRESH_SEEDS = (101, 202, 303)
FAMILIES = ("linear", "rbf", "qsvc", "pqk", "vqc")
C_VALUES = (.01, .1, 1., 10., 100.)
BANDWIDTHS = (.1, .25, .5, .75, 1., 1.5, 2.)


def baseline(family):
    if family in ("linear", "rbf"):
        return dict(C=1., gamma=1., scale="angles")
    c = dict(map="zz", feature_reps=2, entanglement="linear", bandwidth=1.)
    if family == "qsvc":
        return dict(**c, C=1.)
    if family == "pqk":
        return dict(**c, C=1., gamma=1., gamma_rule="dimension", standardize=False, observables="xyz")
    if family == "vqc":
        return dict(**c, ansatz="real", ansatz_reps=3, optimizer="COBYLA", budget=150,
                    initialization="uniform", readout="parity")
    raise ValueError(family)


def candidates(family, n):
    base = baseline(family)
    out = [base]
    def add(**changes):
        c = {**base, **changes}
        if c not in out:
            out.append(c)
    if family in ("linear", "rbf"):
        for c in C_VALUES:
            add(C=c)
        if family == "rbf":
            for g in (.25, 4.):
                add(gamma=g)
            for c, g in ((.1, .25), (10., 4.), (10., .25), (.1, 4.)):
                add(C=c, gamma=g)
        for c in (.1, 1., 10.):
            add(C=c, scale="standard")
        if family == "rbf":
            for g in (.25, 4.):
                add(gamma=g, scale="standard")
    elif family in ("qsvc", "pqk"):
        for b in BANDWIDTHS:
            add(bandwidth=b)
        for r in (1, 2, 3, 4):
            add(feature_reps=r)
        # Circular and full have the same undirected edge at n=2.
        if n > 2:
            for e in ("full", "circular"):
                add(entanglement=e)
        for m in ("z", "pauli"):
            add(map=m)
        for c in C_VALUES:
            add(C=c)
        for b, c in ((.25, 10.), (.5, 10.), (1.5, .1), (.75, 10.)):
            add(bandwidth=b, C=c)
        if family == "pqk":
            for g in (.25, 4.):
                add(gamma=g, gamma_rule="median")
            add(gamma_rule="median")
            for obs in ("z", "xz", "xyz_corr"):
                add(observables=obs)
            add(standardize=True)
            for g in (.25, 1., 4.):
                add(standardize=True, gamma=g, gamma_rule="median")
    else:
        for b in (.25, .5, 1.5, 2.):
            add(bandwidth=b)
        for r in (1, 3):
            add(feature_reps=r)
        for r in (1, 2, 4):
            add(ansatz_reps=r)
        add(ansatz="su2", ansatz_reps=2)
        for budget in (300, 500, 1000):
            add(budget=budget)
        for opt in ("SLSQP", "L-BFGS-B"):
            add(optimizer=opt, budget=150)
        add(initialization="normal")
        add(readout="first")
        add(bandwidth=.5, optimizer="L-BFGS-B", budget=150)
    return out


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def select(scored, family):
    """Mean balanced accuracy descending, then depth, C and declared order."""
    return sorted(scored, key=lambda r: (-r["score"], r["config"].get("ansatz_reps", 0)
                + r["config"].get("feature_reps", 0), r["config"].get("C", 0), r["index"]))
