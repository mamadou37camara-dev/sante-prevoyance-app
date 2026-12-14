# Pilotage technique d'un portefeuille santé-prévoyance collective

Application Streamlit qui reproduit les travaux courants d'un actuaire en santé-prévoyance collective, sur un portefeuille **fictif** de contrats d'entreprises (santé : hospitalisation, soins courants, optique, dentaire ; prévoyance : incapacité, invalidité, décès).

**Application en ligne :** https://sante-prevoyance-camara.streamlit.app

## Fonctionnalités

| Onglet | Contenu |
|---|---|
| Suivi du S/P | S/P par année de survenance et par branche, S/P par secteur, niveau de garantie et collège, charge et coût moyen par garantie |
| Provisionnement | Triangle de paiements cumulés, Chain Ladder (facteurs pondérés), ultimes, IBNR et erreur de prédiction de **Mack** |
| Tarification GLM | GLM **Poisson** (fréquence, exposition en offset) × GLM **Gamma** (coût moyen), relativités de prime pure et p-valeurs |
| GLM vs ML | Comparaison GLM / gradient boosting à loss de Poisson sur échantillon test : déviance de Poisson et **Gini normalisé** |
| Renouvellement | S/P crédibilisé par contrat (crédibilité limitée), indexation technique vs S/P cible et dérive des coûts, plafonds, export CSV |

## Lancer en local

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Structure

- `data.py` : simulation du portefeuille (fréquences, coûts Gamma, inflation, cadences de paiement santé et prévoyance)
- `actuariat.py` : méthodes actuarielles (S/P, Chain Ladder + Mack, GLM, Gini, crédibilité, indexation)
- `app.py` : interface Streamlit

## Auteur

Mamadou Camara, M2 Actuariat et Ingénierie Mathématique, Université de Rouen Normandie.
[Portfolio](https://claude.ai/artifact/53ULGF7SzambzBzsd9fnzH) · [LinkedIn](https://www.linkedin.com/in/mamadou37-camara)

_Les données sont entièrement simulées et ne proviennent d'aucun organisme._
