"""Méthodes actuarielles : S/P, Chain Ladder (avec erreur de Mack), GLM fréquence-coût, renouvellement."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


# ---------- Suivi technique ----------
def sp_par_garantie(contrats, sinistres):
    primes = contrats.groupby("annee")[["prime_sante", "prime_prevoyance"]].sum()
    ch = sinistres.groupby(["annee", "branche"])["charge"].sum().unstack()
    out = pd.DataFrame({
        "Primes santé": primes["prime_sante"], "Charge santé": ch["Santé"],
        "Primes prévoyance": primes["prime_prevoyance"], "Charge prévoyance": ch["Prévoyance"],
    })
    out["S/P santé"] = out["Charge santé"] / out["Primes santé"]
    out["S/P prévoyance"] = out["Charge prévoyance"] / out["Primes prévoyance"]
    return out


def sp_par_segment(contrats, sinistres, segment):
    c = contrats.copy()
    c["prime"] = c.prime_sante + c.prime_prevoyance
    s = sinistres.merge(c[["contrat_id", "annee", segment]], on=["contrat_id", "annee"])
    p = c.groupby(segment)["prime"].sum()
    ch = s.groupby(segment)["charge"].sum()
    eff = c.groupby(segment)["effectif"].sum()
    return pd.DataFrame({"Assurés-années": eff, "Primes": p, "Charge": ch, "S/P": ch / p}).sort_values("S/P", ascending=False)


# ---------- Chain Ladder ----------
def chain_ladder(tri: pd.DataFrame) -> dict:
    t = tri.to_numpy(dtype=float)
    n_ori, n_dev = t.shape
    f = np.ones(n_dev - 1)
    for j in range(n_dev - 1):
        m = ~np.isnan(t[:, j + 1])
        f[j] = t[m, j + 1].sum() / t[m, j].sum()
    # variance de Mack (sigma²)
    sig2 = np.zeros(n_dev - 1)
    for j in range(n_dev - 1):
        m = ~np.isnan(t[:, j + 1])
        k = m.sum()
        if k > 1:
            sig2[j] = (t[m, j] * (t[m, j + 1] / t[m, j] - f[j]) ** 2).sum() / (k - 1)
    for j in range(n_dev - 1):  # extrapolation des dernières sigma² (Mack 1993)
        if sig2[j] == 0 and j >= 2:
            sig2[j] = min(sig2[j - 1] ** 2 / sig2[j - 2], sig2[j - 2], sig2[j - 1]) if sig2[j - 2] > 0 else sig2[j - 1]
    full = t.copy()
    dern = np.zeros(n_ori)
    for i in range(n_ori):
        last = np.where(~np.isnan(t[i]))[0].max()
        dern[i] = t[i, last]
        for j in range(last, n_dev - 1):
            full[i, j + 1] = full[i, j] * f[j]
    ult = full[:, -1]
    # erreur quadratique de Mack par survenance
    mse = np.zeros(n_ori)
    for i in range(n_ori):
        last = np.where(~np.isnan(t[i]))[0].max()
        s = 0.0
        for j in range(last, n_dev - 1):
            m = ~np.isnan(t[:, j + 1])
            s += sig2[j] / f[j] ** 2 * (1 / full[i, j] + 1 / t[m, j].sum())
        mse[i] = ult[i] ** 2 * s
    res = pd.DataFrame({
        "Payé à date": dern, "Ultime estimé": ult, "IBNR (provision)": ult - dern,
        "Écart-type Mack": np.sqrt(mse),
    }, index=tri.index)
    res["CV"] = res["Écart-type Mack"] / res["IBNR (provision)"].replace(0, np.nan)
    facteurs = pd.DataFrame({"Facteur de développement": f, "Cadence cumulée": 1 / np.cumprod(f[::-1])[::-1]},
                            index=[f"{j}→{j+1}" for j in range(n_dev - 1)])
    return {"resultats": res, "facteurs": facteurs,
            "triangle_complete": pd.DataFrame(full, index=tri.index, columns=tri.columns)}


# ---------- Tarification GLM fréquence x coût ----------
def base_tarification(contrats, sinistres, garantie):
    s = sinistres[sinistres.garantie == garantie]
    d = contrats.merge(s[["contrat_id", "annee", "nb_sinistres", "charge"]], on=["contrat_id", "annee"])
    d["tranche_age"] = pd.cut(d.age_moyen, [0, 35, 42, 49, 100], labels=["<35", "35-42", "42-49", "49+"]).astype(str)
    return d


FORMULE = "secteur + college + niveau + tranche_age"


def glm_frequence_cout(d):
    freq = smf.glm(f"nb_sinistres ~ {FORMULE}", data=d, family=sm.families.Poisson(),
                   offset=np.log(d["effectif"])).fit()
    dc = d[d.nb_sinistres > 0].copy()
    dc["cout_moyen"] = dc.charge / dc.nb_sinistres
    cout = smf.glm(f"cout_moyen ~ {FORMULE}", data=dc,
                   family=sm.families.Gamma(sm.families.links.Log()),
                   var_weights=dc["nb_sinistres"]).fit()
    return freq, cout


def relativites(freq, cout):
    rows = []
    for nom in freq.params.index:
        if nom == "Intercept":
            continue
        var, mod = nom.split("[T.")
        rows.append({"Variable": var, "Modalité": mod.rstrip("]"),
                     "Relativité fréquence": np.exp(freq.params[nom]),
                     "Relativité coût": np.exp(cout.params.get(nom, 0.0)),
                     "p-valeur fréquence": freq.pvalues[nom]})
    r = pd.DataFrame(rows)
    r["Relativité prime pure"] = r["Relativité fréquence"] * r["Relativité coût"]
    return r


def gini_normalise(y, pred, poids):
    """Gini normalisé, courbe de Lorenz pondérée par l'exposition."""
    def g(score):
        o = np.argsort(score)
        w = np.asarray(poids)[o]; yy = np.asarray(y)[o]
        cw = np.cumsum(w) / w.sum(); cy = np.cumsum(yy) / yy.sum()
        return 1 - 2 * np.trapezoid(cy, cw)
    return g(pred) / g(np.asarray(y) / np.asarray(poids))


def comparer_glm_ml(d, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import mean_poisson_deviance
    tr, te = train_test_split(d, test_size=0.3, random_state=seed)
    glm = smf.glm(f"nb_sinistres ~ {FORMULE}", data=tr, family=sm.families.Poisson(),
                  offset=np.log(tr["effectif"])).fit()
    p_glm = glm.predict(te, offset=np.log(te["effectif"]))
    X = pd.get_dummies(d[["secteur", "college", "niveau"]]).assign(age=d.age_moyen)
    Xtr, Xte = X.loc[tr.index], X.loc[te.index]
    gbm = HistGradientBoostingRegressor(loss="poisson", max_iter=300, learning_rate=0.05,
                                        max_leaf_nodes=15, random_state=seed)
    gbm.fit(Xtr, tr.nb_sinistres / tr.effectif, sample_weight=tr.effectif)
    p_gbm = gbm.predict(Xte) * te.effectif
    y, w = te.nb_sinistres.to_numpy(), te.effectif.to_numpy()
    out = pd.DataFrame({
        "Modèle": ["GLM Poisson", "Gradient Boosting (Poisson)"],
        "Déviance de Poisson (test)": [mean_poisson_deviance(y / w, np.asarray(p_glm) / w, sample_weight=w),
                                       mean_poisson_deviance(y / w, np.asarray(p_gbm) / w, sample_weight=w)],
        "Gini normalisé (test)": [gini_normalise(y, np.asarray(p_glm) / w, w), gini_normalise(y, np.asarray(p_gbm) / w, w)],
    })
    return out


# ---------- Renouvellement ----------
def indexation_renouvellement(contrats, sinistres, sp_cible=0.80, inflation=0.04, n_pleine_credibilite=1082,
                              plafond=0.25, plancher=-0.10):
    """Indexation par contrat : S/P crédibilisé (crédibilité limitée) vs S/P cible."""
    c = contrats.copy()
    c["prime"] = c.prime_sante + c.prime_prevoyance
    s = sinistres.groupby("contrat_id")[["nb_sinistres", "charge"]].sum()
    g = c.groupby("contrat_id").agg(secteur=("secteur", "first"), niveau=("niveau", "first"),
                                    effectif=("effectif", "last"), prime=("prime", "sum")).join(s)
    sp_portef = g.charge.sum() / g.prime.sum()
    g["S/P observé"] = g.charge / g.prime
    g["Crédibilité Z"] = np.minimum(1, np.sqrt(g.nb_sinistres / n_pleine_credibilite))
    g["S/P crédibilisé"] = g["Crédibilité Z"] * g["S/P observé"] + (1 - g["Crédibilité Z"]) * sp_portef
    g["Indexation technique"] = g["S/P crédibilisé"] / sp_cible * (1 + inflation) - 1
    g["Indexation proposée"] = g["Indexation technique"].clip(plancher, plafond)
    return g.sort_values("Indexation technique", ascending=False), sp_portef
