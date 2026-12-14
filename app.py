import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data import GARANTIES, generer_portefeuille, triangle_paiements
from actuariat import (sp_par_garantie, sp_par_segment, chain_ladder, base_tarification,
                       glm_frequence_cout, relativites, comparer_glm_ml, indexation_renouvellement)

st.set_page_config(page_title="Pilotage technique santé-prévoyance", page_icon="📊", layout="wide")

EUR = lambda x: f"{x:,.0f} €".replace(",", " ")
PCT = lambda x: f"{x:.1%}".replace(".", ",")


@st.cache_data(show_spinner="Génération du portefeuille…")
def charger(n, seed):
    return generer_portefeuille(n, seed)


with st.sidebar:
    st.header("Portefeuille")
    n = st.slider("Nombre de contrats collectifs", 100, 800, 400, 50)
    seed = st.number_input("Graine aléatoire", 0, 9999, 42)
    st.caption("Données entièrement fictives, simulées pour la démonstration "
               "(fréquences, coûts moyens et cadences de paiement réalistes).")
    st.divider()
    st.markdown("**Mamadou Camara**  \nM2 Actuariat et Ingénierie Mathématique  \nUniversité de Rouen Normandie")
    st.markdown("[Portfolio](https://claude.ai/artifact/53ULGF7SzambzBzsd9fnzH) · "
                "[LinkedIn](https://www.linkedin.com/in/mamadou37-camara)")

contrats, sinistres = charger(n, int(seed))
st.title("Pilotage technique d'un portefeuille santé-prévoyance collective")
st.write("Suivi du S/P, provisionnement Chain Ladder avec erreur de Mack, tarification GLM fréquence × coût "
         "comparée au machine learning, et indexation des contrats au renouvellement.")

an = contrats.annee.max()
dern = contrats[contrats.annee == an]
s_dern = sinistres[sinistres.annee == an]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Contrats actifs", f"{dern.contrat_id.nunique()}")
k2.metric(f"Assurés {an}", f"{dern.effectif.sum():,}".replace(",", " "))
k3.metric(f"Primes {an}", EUR(dern.prime_sante.sum() + dern.prime_prevoyance.sum()))
k4.metric(f"S/P {an} (vision ultime)", PCT(s_dern.charge.sum() / (dern.prime_sante.sum() + dern.prime_prevoyance.sum())))

t1, t2, t3, t4, t5 = st.tabs(["Suivi du S/P", "Provisionnement", "Tarification GLM", "GLM vs ML", "Renouvellement"])

# ---------------- Suivi S/P ----------------
with t1:
    sp = sp_par_garantie(contrats, sinistres)
    fig = go.Figure()
    fig.add_bar(x=sp.index, y=sp["S/P santé"], name="Santé")
    fig.add_bar(x=sp.index, y=sp["S/P prévoyance"], name="Prévoyance")
    fig.add_hline(y=0.80, line_dash="dash", annotation_text="S/P cible 80 %")
    fig.update_layout(barmode="group", yaxis_tickformat=".0%", height=380, title="S/P par année de survenance")
    st.plotly_chart(fig, width="stretch")
    c1, c2 = st.columns(2)
    seg = c1.selectbox("S/P par segment", ["secteur", "niveau", "college"])
    tab = sp_par_segment(contrats, sinistres, seg)
    c1.dataframe(tab.style.format({"Primes": EUR, "Charge": EUR, "S/P": PCT, "Assurés-années": "{:,.0f}"}),
                 width="stretch")
    g = (sinistres.groupby("garantie")[["nb_sinistres", "charge"]].sum()
         .assign(cm=lambda x: x.charge / x.nb_sinistres)
         .rename(columns={"nb_sinistres": "Sinistres", "charge": "Charge", "cm": "Coût moyen"}))
    c2.markdown("**Charge par garantie (toutes années)**")
    c2.dataframe(g.style.format({"Charge": EUR, "Coût moyen": EUR, "Sinistres": "{:,.0f}"}),
                 width="stretch")

# ---------------- Provisionnement ----------------
with t2:
    branche = st.radio("Branche", ["Prévoyance", "Santé"], horizontal=True,
                       help="La prévoyance (arrêts de travail, invalidité) se règle sur plusieurs années, "
                            "la santé en grande partie dans l'année.")
    tri = triangle_paiements(sinistres, branche)
    cl = chain_ladder(tri)
    res = cl["resultats"]
    a, b, c = st.columns(3)
    a.metric("Provision IBNR totale", EUR(res["IBNR (provision)"].sum()))
    tot_se = np.sqrt((res["Écart-type Mack"] ** 2).sum())
    b.metric("Écart-type de Mack (approx.)", EUR(tot_se))
    c.metric("Ultime estimé", EUR(res["Ultime estimé"].sum()))
    st.markdown("**Triangle des paiements cumulés** (survenance × années de développement)")
    st.dataframe(tri.style.format(EUR, na_rep=""), width="stretch")
    c1, c2 = st.columns([1, 2])
    c1.markdown("**Facteurs de développement**")
    c1.dataframe(cl["facteurs"].style.format({"Facteur de développement": "{:.3f}", "Cadence cumulée": PCT}),
                 width="stretch")
    c2.markdown("**Ultimes et provisions par survenance**")
    c2.dataframe(res.style.format({**{k: EUR for k in res.columns if k != "CV"}, "CV": PCT}, na_rep="–"),
                 width="stretch")
    fig = px.bar(res.reset_index(), x="Survenance", y=["Payé à date", "IBNR (provision)"],
                 title="Payé et provision restante par année de survenance")
    fig.update_layout(height=360, yaxis_title="€", legend_title="")
    st.plotly_chart(fig, width="stretch")

# ---------------- Tarification ----------------
with t3:
    gar = st.selectbox("Garantie à tarifer", [g for g, v in GARANTIES.items() if v[0] >= 0.05], index=2)
    d = base_tarification(contrats, sinistres, gar)
    freq, cout = glm_frequence_cout(d)
    rel = relativites(freq, cout)
    st.write(f"GLM **Poisson** sur le nombre de sinistres (exposition = effectif en offset) et GLM **Gamma** "
             f"sur le coût moyen (pondéré par le nombre de sinistres). Niveaux de référence : "
             f"BTP, Cadres, Base, 35-42 ans.")
    fig = px.bar(rel, x="Modalité", y="Relativité prime pure", color="Variable",
                 title=f"Relativités de prime pure – {gar}")
    fig.add_hline(y=1, line_dash="dot")
    fig.update_layout(height=380)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(rel.style.format({c: "{:.3f}" for c in rel.columns if c not in ("Variable", "Modalité")}),
                 width="stretch", hide_index=True)
    base_pp = np.exp(freq.params["Intercept"] + cout.params["Intercept"])
    st.metric("Prime pure de référence par assuré et par an", EUR(base_pp))
    with st.expander("Sorties complètes des modèles"):
        st.text(freq.summary().as_text())
        st.text(cout.summary().as_text())

# ---------------- GLM vs ML ----------------
with t4:
    gar2 = st.selectbox("Garantie", [g for g, v in GARANTIES.items() if v[0] >= 0.05], index=2, key="g2")
    d2 = base_tarification(contrats, sinistres, gar2)
    comp = comparer_glm_ml(d2)
    st.write("Comparaison sur un échantillon test (30 %) d'un GLM Poisson et d'un gradient boosting "
             "à loss de Poisson, pondérés par l'exposition. Déviance plus faible = meilleur ajustement ; "
             "Gini plus élevé = meilleure segmentation des risques.")
    st.dataframe(comp.style.format({"Déviance de Poisson (test)": "{:.4f}", "Gini normalisé (test)": "{:.3f}"}),
                 width="stretch", hide_index=True)
    st.info("Sur des données de taille modeste, le GLM reste souvent aussi performant que le machine learning, "
            "tout en restant lisible et directement traduisible en grille tarifaire.")

# ---------------- Renouvellement ----------------
with t5:
    c1, c2, c3 = st.columns(3)
    cible = c1.slider("S/P cible", 0.60, 0.95, 0.80, 0.01)
    infl = c2.slider("Dérive des coûts (inflation médicale)", 0.0, 0.08, 0.04, 0.005)
    plaf = c3.slider("Plafond d'indexation", 0.05, 0.40, 0.25, 0.05)
    g, sp_p = indexation_renouvellement(contrats, sinistres, cible, infl, plafond=plaf)
    st.write(f"S/P du portefeuille : **{PCT(sp_p)}**. Chaque contrat reçoit un S/P **crédibilisé** "
             f"(crédibilité limitée, pleine crédibilité à 1 082 sinistres), puis une indexation "
             f"= S/P crédibilisé / S/P cible × (1 + dérive) − 1, bornée entre −10 % et le plafond.")
    fig = px.histogram(g, x="Indexation proposée", nbins=30, title="Distribution des indexations proposées")
    fig.update_layout(height=320, xaxis_tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    a.metric("Contrats au plafond", f"{(g['Indexation proposée'] >= plaf - 1e-9).sum()}")
    b.metric("Indexation moyenne pondérée par la prime", PCT(np.average(g["Indexation proposée"], weights=g.prime)))
    cols = ["secteur", "niveau", "effectif", "prime", "charge", "S/P observé", "Crédibilité Z",
            "S/P crédibilisé", "Indexation technique", "Indexation proposée"]
    st.dataframe(g[cols].head(50).style.format({"prime": EUR, "charge": EUR, "S/P observé": PCT, "Crédibilité Z": "{:.2f}",
                                                "S/P crédibilisé": PCT, "Indexation technique": PCT,
                                                "Indexation proposée": PCT}), width="stretch")
    st.download_button("Télécharger les indexations (CSV)", g.to_csv(sep=";", decimal=",").encode("utf-8-sig"),
                       "indexations_renouvellement.csv", "text/csv")
