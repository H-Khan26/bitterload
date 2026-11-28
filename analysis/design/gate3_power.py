"""Monte Carlo for Gate 3: power and false-positive rate of pooled within-study rank correlation.

Part A: power of several pooling estimators for k studies with sizes n_j.
Part B: false-positive rate under dependence (enzymes recurring across studies;
        enzyme x time-point rows within a study with a DH confound).
Part C: CI half-width of a held-out Spearman (Gate 0) as a function of n.
"""
import numpy as np
from scipy import stats

rng = np.random.default_rng(20261127)


def rank_rows(a):
    # ranks along last axis (continuous data, no ties)
    return a.argsort(-1).argsort(-1).astype(float)


def spearman_rows(x, y):
    rx, ry = rank_rows(x), rank_rows(y)
    rx -= rx.mean(-1, keepdims=True)
    ry -= ry.mean(-1, keepdims=True)
    return (rx * ry).sum(-1) / np.sqrt((rx ** 2).sum(-1) * (ry ** 2).sum(-1))


def kendall_rows(x, y):
    n = x.shape[-1]
    dx = np.sign(x[..., :, None] - x[..., None, :])
    dy = np.sign(y[..., :, None] - y[..., None, :])
    return (dx * dy).sum((-1, -2)) / (n * (n - 1))


def pearson_for_spearman(rho):
    return 2 * np.sin(np.pi * rho / 6)


def gen_study(nrep, n, rho_j, rel):
    """x = model prediction, y = observed panel mean. rho_j: (nrep,) true Spearman of x vs latent y."""
    r = pearson_for_spearman(rho_j)[:, None]
    x = rng.standard_normal((nrep, n))
    y = r * x + np.sqrt(1 - r ** 2) * rng.standard_normal((nrep, n))
    if rel < 1:
        y = y + np.sqrt((1 - rel) / rel) * rng.standard_normal((nrep, n))
    return x, y


def pool(rs, ns, method):
    """rs: (nrep, k) Spearman per study. Returns (est, lo, hi) of pooled rho."""
    ns = np.asarray(ns, float)
    z = np.arctanh(np.clip(rs, -0.999, 0.999))
    k = len(ns)
    if method in ("FE", "FE_BW", "DL", "HKSJ"):
        if method == "FE_BW":
            v = (1 + rs ** 2 / 2) / (ns - 3)
        else:
            v = np.broadcast_to(1 / (ns - 3), rs.shape)
        w = 1 / v
        zf = (w * z).sum(1) / w.sum(1)
        if method in ("FE", "FE_BW"):
            se = np.sqrt(1 / w.sum(1))
            return np.tanh(zf), np.tanh(zf - 1.96 * se), np.tanh(zf + 1.96 * se)
        Q = (w * (z - zf[:, None]) ** 2).sum(1)
        c = w.sum(1) - (w ** 2).sum(1) / w.sum(1)
        tau2 = np.maximum(0, (Q - (k - 1)) / c)
        ws = 1 / (v + tau2[:, None])
        zr = (ws * z).sum(1) / ws.sum(1)
        if method == "DL":
            se = np.sqrt(1 / ws.sum(1))
            crit = 1.96
        else:
            q = (ws * (z - zr[:, None]) ** 2).sum(1) / (k - 1)
            se = np.sqrt(q / ws.sum(1))
            crit = stats.t.ppf(0.975, k - 1)
        return np.tanh(zr), np.tanh(zr - crit * se), np.tanh(zr + crit * se)
    raise ValueError(method)


# Null distribution of the stratified statistic T = sum_j (n_j-1)^0.5 * r_j under within-study permutation.
_null_cache = {}


def null_T(ns, kind, nperm=40000):
    key = (tuple(ns), kind)
    if key not in _null_cache:
        T = np.zeros(nperm)
        for n in ns:
            x = rng.standard_normal((nperm, n))
            y = rng.standard_normal((nperm, n))
            r = spearman_rows(x, y) if kind == "spearman" else kendall_rows(x, y)
            T += np.sqrt(n - 1) * r
        _null_cache[key] = np.sort(T)
    return _null_cache[key]


def perm_reject(rs, ns, kind):
    T = (np.sqrt(np.asarray(ns) - 1) * rs).sum(1)
    nullT = null_T(ns, kind)
    lo, hi = np.quantile(nullT, [0.025, 0.975])
    return (T < lo) | (T > hi), T > hi


def part_a(ns, rhos, rels, taus, nrep=20000):
    rows = []
    for tau in taus:
        for rel in rels:
            for rho in rhos:
                rs_s, rs_k = [], []
                for n in ns:
                    rho_j = np.tanh(np.arctanh(rho) + tau * rng.standard_normal(nrep)) if tau > 0 else np.full(nrep, rho)
                    x, y = gen_study(nrep, n, rho_j, rel)
                    rs_s.append(spearman_rows(x, y))
                    rs_k.append(kendall_rows(x, y))
                rs_s = np.stack(rs_s, 1)
                rs_k = np.stack(rs_k, 1)
                out = {"tau": tau, "rel": rel, "rho": rho}
                for m in ("FE", "FE_BW", "DL", "HKSJ"):
                    est, lo, hi = pool(rs_s, ns, m)
                    out[m] = np.mean((lo > 0) | (hi < 0))
                    if m == "HKSJ":
                        out["HKSJ_halfwidth"] = np.median((hi - lo) / 2)
                out["perm_spearman"] = perm_reject(rs_s, ns, "spearman")[0].mean()
                out["perm_kendall"] = perm_reject(rs_k, ns, "kendall")[0].mean()
                rows.append(out)
    return rows


def part_b1(nrep=20000, E=12, ns=(8, 8, 6, 10, 5), iccs=(0.0, 0.5, 0.8)):
    """Enzymes recur across studies. Model prediction B_e is fixed per enzyme and independent of truth.
    True bitterness y_je = u_e + v_je; ICC = var(u)/(var(u)+var(v))."""
    rows = []
    for icc in iccs:
        B = rng.standard_normal((nrep, E))
        u = rng.standard_normal((nrep, E))
        rs = []
        idx_all = []
        for n in ns:
            idx = np.argsort(rng.random((nrep, E)), 1)[:, :n]
            idx_all.append(idx)
            Bj = np.take_along_axis(B, idx, 1)
            uj = np.take_along_axis(u, idx, 1)
            y = np.sqrt(icc) * uj + np.sqrt(1 - icc) * rng.standard_normal((nrep, n))
            rs.append(spearman_rows(Bj, y))
        rs = np.stack(rs, 1)
        out = {"icc": icc}
        for m in ("FE", "DL", "HKSJ"):
            est, lo, hi = pool(rs, ns, m)
            out[m] = np.mean((lo > 0) | (hi < 0))
        out["perm_within_study"] = perm_reject(rs, ns, "spearman")[0].mean()
        # enzyme-level permutation: permute B across the enzyme pool, consistently in every study
        nperm = 199
        sub = min(nrep, 2000)
        rej = 0
        w = np.sqrt(np.asarray(ns) - 1)
        for i in range(sub):
            ys = []
            # rebuild y for replicate i (same generative process, fresh draw)
            ui = u[i]
            obs_T = 0.0
            Ys, Is = [], []
            for j, n in enumerate(ns):
                I = idx_all[j][i]
                Yj = np.sqrt(icc) * ui[I] + np.sqrt(1 - icc) * rng.standard_normal(n)
                Ys.append(Yj)
                Is.append(I)
            def T_of(Bv):
                return sum(w[j] * stats.spearmanr(Bv[Is[j]], Ys[j])[0] for j in range(len(ns)))
            t0 = T_of(B[i])
            perm_T = np.array([T_of(B[i][rng.permutation(E)]) for _ in range(nperm)])
            p = (1 + np.sum(np.abs(perm_T) >= abs(t0))) / (nperm + 1)
            rej += p < 0.05
        out["perm_enzyme_level"] = rej / sub
        rows.append(out)
    return rows


def part_b2(nrep=20000, k=5, E=4, Tp=4, dh_effect=1.0, enz_sd=1.0, model_dh=1.0):
    """Each study: E enzymes x Tp time points. DH_et rises with time at an enzyme-specific rate.
    True bitterness = dh_effect*DH + u_e + noise. Model B = model_dh*DH + w_e (w independent of u):
    the model carries no enzyme-specific information. Count 'significant' results by unit of analysis."""
    res = {"rows_spearman_DL": 0, "rows_perm": 0, "endpoint_enzymes_perm": 0, "partial_on_DH_perm": 0}
    t = np.arange(1, Tp + 1)
    rs_rows, rs_end, rs_part = [], [], []
    for _ in range(k):
        rate = np.exp(0.4 * rng.standard_normal((nrep, E, 1)))
        DH = rate * np.log1p(t)[None, None, :] + 0.1 * rng.standard_normal((nrep, E, Tp))
        u = enz_sd * rng.standard_normal((nrep, E, 1))
        wv = enz_sd * rng.standard_normal((nrep, E, 1))
        y = dh_effect * DH + u + 0.5 * rng.standard_normal((nrep, E, Tp))
        B = model_dh * DH + wv + 0.3 * rng.standard_normal((nrep, E, Tp))
        rs_rows.append(spearman_rows(B.reshape(nrep, -1), y.reshape(nrep, -1)))
        rs_end.append(spearman_rows(B[:, :, -1], y[:, :, -1]))
        # partial Spearman: residualise ranks on rank(DH)
        rB, ry, rD = (rank_rows(a.reshape(nrep, -1)) for a in (B, y, DH))
        def resid(a, d):
            a = a - a.mean(1, keepdims=True); d = d - d.mean(1, keepdims=True)
            beta = (a * d).sum(1, keepdims=True) / (d * d).sum(1, keepdims=True)
            return a - beta * d
        eB, ey = resid(rB, rD), resid(ry, rD)
        rs_part.append((eB * ey).sum(1) / np.sqrt((eB ** 2).sum(1) * (ey ** 2).sum(1)))
    rs_rows = np.stack(rs_rows, 1); rs_end = np.stack(rs_end, 1); rs_part = np.stack(rs_part, 1)
    n_rows = [E * Tp] * k
    est, lo, hi = pool(rs_rows, n_rows, "DL")
    res["rows_spearman_DL"] = np.mean((lo > 0) | (hi < 0))
    res["rows_median_pooled_rho"] = float(np.median(est))
    res["rows_perm"] = perm_reject(rs_rows, n_rows, "spearman")[0].mean()
    res["endpoint_enzymes_perm"] = perm_reject(rs_end, [E] * k, "spearman")[0].mean()
    # partial rank correlation: null is approximate, use the same permutation reference with n-1 df
    res["partial_on_DH_perm"] = perm_reject(rs_part, [E * Tp - 1] * k, "spearman")[0].mean()
    return res


def part_c(ns=(15, 20, 30, 40, 60, 100), rhos=(0.3, 0.4, 0.5), nrep=20000):
    rows = []
    for n in ns:
        for rho in rhos:
            x, y = gen_study(nrep, n, np.full(nrep, rho), 1.0)
            r = spearman_rows(x, y)
            lo, hi = np.quantile(r, [0.025, 0.975])
            rows.append({"n": n, "rho": rho, "q2.5": lo, "q97.5": hi, "P(r>=0.4)": np.mean(r >= 0.4),
                         "P(lowerCI>0.2)": np.mean(np.tanh(np.arctanh(r) - 1.96 * np.sqrt((1 + r**2/2) / (n - 3))) > 0.2)})
    return rows


def show(rows, title):
    print("\n## " + title)
    keys = list(rows[0].keys())
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]) for k in keys) + " |")


if __name__ == "__main__":
    base = [11, 11, 6, 16, 4]
    show(part_a(base, [0.0, 0.2, 0.4, 0.6], [1.0, 0.8], [0.0]), "A1 power, plan corpus n=(11,11,6,16,4), no heterogeneity")
    show(part_a(base, [0.0, 0.2, 0.4, 0.6], [0.8], [0.3]), "A2 power, plan corpus, heterogeneity tau_z=0.3")
    show(part_a([11, 6, 4], [0.2, 0.4, 0.6], [0.8], [0.0]), "A3 power, enzyme-level units only (11,6,4)")
    show(part_a([8] * 8, [0.2, 0.3, 0.4], [0.8], [0.0, 0.3]), "A4 power, k=8 studies x 8 enzymes")
    show(part_a([10] * 12, [0.2, 0.3], [0.8], [0.0, 0.3]), "A5 power, k=12 studies x 10 enzymes")
    show(part_b1(), "B1 false-positive rate, uninformative model, enzymes recur across studies (pool 12)")
    for de, md in [(1.0, 1.0), (1.0, 0.0)]:
        r = part_b2(dh_effect=de, model_dh=md)
        show([{"dh_effect": de, "model_tracks_DH": md, **r}], f"B2 enzyme x time rows, model has no enzyme info (dh_effect={de}, model_dh={md})")
    show(part_c(), "C sampling distribution of held-out Spearman (Gate 0)")
