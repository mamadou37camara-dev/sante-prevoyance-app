"""Génération d'un portefeuille fictif de contrats collectifs santé-prévoyance."""
import numpy as np
import pandas as pd

SECTEURS = {"BTP": 1.25, "Industrie": 1.10, "Commerce": 1.00, "Services": 0.90, "Santé-social": 1.15}
NIVEAUX = {"Base": 0.80, "Confort": 1.00, "Premium": 1.30}
COLLEGES = {"Non-cadres": 1.05, "Cadres": 0.92}
# garantie : (fréquence annuelle de base par assuré, coût moyen d'un sinistre en €, branche)
GARANTIES = {
    "Hospitalisation": (0.12, 1400.0, "Santé"),
    "Soins courants": (4.50, 38.0, "Santé"),
    "Optique": (0.35, 210.0, "Santé"),
    "Dentaire": (0.60, 260.0, "Santé"),
    "Incapacité": (0.06, 3200.0, "Prévoyance"),
    "Invalidité": (0.004, 24000.0, "Prévoyance"),
    "Décès": (0.002, 60000.0, "Prévoyance"),
}
# cadence de paiement (part du coût réglée l'année de survenance, puis N+1, N+2...)
CADENCE = {
    "Santé": [0.72, 0.24, 0.03, 0.01],
    "Prévoyance": [0.30, 0.28, 0.17, 0.11, 0.08, 0.06],
}
ANNEES = list(range(2020, 2026))


def generer_portefeuille(n_contrats: int = 400, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Renvoie (contrats, sinistres).

    contrats : une ligne par contrat et par année d'exposition (effectif, primes).
    sinistres : une ligne par contrat, année de survenance et garantie (nombre, charge ultime).
    """
    rng = np.random.default_rng(seed)
    base = pd.DataFrame({
        "contrat_id": [f"C{i:04d}" for i in range(n_contrats)],
        "secteur": rng.choice(list(SECTEURS), n_contrats, p=[0.18, 0.22, 0.22, 0.25, 0.13]),
        "college": rng.choice(list(COLLEGES), n_contrats, p=[0.65, 0.35]),
        "niveau": rng.choice(list(NIVEAUX), n_contrats, p=[0.35, 0.45, 0.20]),
        "age_moyen": np.clip(rng.normal(42, 6, n_contrats), 25, 60).round(1),
        "effectif0": np.clip(rng.lognormal(3.4, 1.0, n_contrats), 5, 2000).round().astype(int),
        "annee_debut": rng.choice(ANNEES, n_contrats, p=[0.40, 0.15, 0.15, 0.12, 0.10, 0.08]),
    })
    # tarif initial imparfait : il ignore une partie de l'effet secteur et de l'âge
    base["erreur_tarif"] = rng.lognormal(0, 0.10, n_contrats)

    lignes_c, lignes_s = [], []
    for r in base.itertuples():
        eff = r.effectif0
        for an in ANNEES:
            if an < r.annee_debut:
                continue
            eff = max(3, int(round(eff * rng.lognormal(0.01, 0.05))))
            age = r.age_moyen + (an - r.annee_debut) * 0.3
            f_age = np.exp(0.025 * (age - 42))
            risque = SECTEURS[r.secteur] * COLLEGES[r.college] * f_age
            inflation = 1.03 ** (an - 2020)
            primes = {}
            for g, (freq, cout, branche) in GARANTIES.items():
                niv = NIVEAUX[r.niveau] if branche == "Santé" else 1.0
                f_g = risque if branche == "Prévoyance" else risque ** 0.6
                lam = freq * f_g * eff * (niv if g in ("Optique", "Dentaire", "Hospitalisation") else 1.0)
                nb = rng.poisson(lam)
                c_moy = cout * inflation * (niv if branche == "Santé" else 1.0)
                charge = rng.gamma(2.0, c_moy / 2.0, nb).sum() if nb else 0.0
                # prime technique « tarifée » : bonne moyenne, segmentation imparfaite
                prime_g = (freq * cout * inflation * eff
                           * (niv if branche == "Santé" else 1.0)
                           * (SECTEURS[r.secteur] ** 0.4) * r.erreur_tarif / 0.80)
                primes[g] = prime_g
                lignes_s.append((r.contrat_id, an, g, branche, nb, charge))
            lignes_c.append((r.contrat_id, an, r.secteur, r.college, r.niveau, round(age, 1), eff,
                             sum(v for g, v in primes.items() if GARANTIES[g][2] == "Santé"),
                             sum(v for g, v in primes.items() if GARANTIES[g][2] == "Prévoyance")))
    contrats = pd.DataFrame(lignes_c, columns=["contrat_id", "annee", "secteur", "college", "niveau",
                                               "age_moyen", "effectif", "prime_sante", "prime_prevoyance"])
    sinistres = pd.DataFrame(lignes_s, columns=["contrat_id", "annee", "garantie", "branche",
                                                "nb_sinistres", "charge"])
    return contrats, sinistres


def triangle_paiements(sinistres: pd.DataFrame, branche: str, seed: int = 7,
                       annee_inventaire: int = ANNEES[-1]) -> pd.DataFrame:
    """Triangle des paiements cumulés (survenance x développement) vu à l'inventaire."""
    rng = np.random.default_rng(seed)
    cad = np.array(CADENCE[branche])
    charges = sinistres[sinistres.branche == branche].groupby("annee")["charge"].sum()
    tri = pd.DataFrame(index=charges.index, columns=range(len(cad)), dtype=float)
    for an, ult in charges.items():
        bruit = rng.lognormal(0, 0.06, len(cad))
        parts = cad * bruit
        parts = parts / parts.sum()
        cum = np.cumsum(parts) * ult
        for d in range(len(cad)):
            if an + d <= annee_inventaire:
                tri.loc[an, d] = cum[d]
    tri.index.name = "Survenance"
    tri.columns.name = "Développement (années)"
    return tri
