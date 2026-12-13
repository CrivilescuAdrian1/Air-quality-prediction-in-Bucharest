# Predictia aerului in Bucuresti pentru urmatoarele 1-4 zile

Proiect Data Mining (master). Pornind de la conditiile din ziua curenta, prezicem
concentratia medie zilnica de PM2.5 peste 1, 2, 3 si 4 zile si analizam cum se
schimba poluarea dupa zile ploioase si zile libere.

## Date

| Sursa | Ce luam | Observatii |
|---|---|---|
| European Environment Agency (EEA), prin pachetul `airbase` | PM2.5 si NO2 orar | masurate la statii; datele recente sunt neverificate |
| Open-Meteo Historical Weather API | temperatura, umiditate, presiune, vant, precipitatii | valori din modele, nu de la statii |
| pachetul `holidays` | sarbatori legale din Romania | |

Statii (ambele de fond): RO0065A (44.45, 26.04, vest) si RO0229A (44.49, 26.03, nord-vest).

Dataset: `data/air_quality_daily.csv`, ianuarie 2024 - noiembrie 2026, 1648 randuri
(un rand = o statie intr-o zi), 28 de coloane. Modelele folosesc cele 1600 de randuri
cu PM2.5 cunoscut si in ultimele 3 zile.

## Metoda

- Cate un model separat pentru fiecare orizont (1, 2, 3, 4 zile).
- Impartire cronologica: ultimele 12 luni (din 23.11.2025) sunt test.
- Hiperparametrii si factorii se aleg doar pe validare walk-forward, din datele de antrenare.
- Baseline-uri: persistenta (ca azi) si media lunara.
- Algoritmi: Ridge, SVM (regresie, SVR) si Random Forest. Modelul final (Random Forest) e ales dupa
  eroarea de validare: 4.56 ug/m3 in medie, fata de 4.78 la SVM si 5.21 la Ridge.
- Set A: vreme + calendarul zilei prezise + statia. Set B: A + PM2.5 de azi si din ultimele 3 zile.

## Rezultate pe test (MAE, ug/m3)

| Zile inainte | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Persistenta | 3.93 | 5.16 | 5.68 | 5.84 |
| Media lunara | 4.77 | 4.77 | 4.78 | 4.76 |
| Ridge B | 3.64 | 4.49 | 4.56 | 4.65 |
| SVM B | 3.44 | 4.25 | 4.24 | 4.31 |
| **Random Forest B** | **3.48** | **4.06** | **4.09** | **4.18** |
| Castig fata de cel mai bun baseline | 11% | 15% | 14% | 12% |
| R2 (Random Forest B) | 0.59 | 0.45 | 0.40 | 0.38 |

## Ce am incercat (MAE de validare, media pe cele 4 orizonturi)

Regula: o schimbare se pastreaza doar daca eroarea scade cu cel putin 0.5%.

| Incercare | Schimbare | Decizie |
|---|---|---|
| PM2.5 din ultimele 3 zile | 2.0% mai bine | pastrat |
| Directia vantului | 0.5% mai rau | respins |
| Aer stagnant (mediile pe 3 zile, ore fara vant, amplitudine termica) | 1.7% mai rau | respins |
| NO2 de azi | 0.4% mai rau | respins |
| Antrenare din 2023 | 7.6% mai rau | respins |
| Antrenare din 2022 | 6.8% mai rau | respins |

## Efectul ploii si al zilelor libere

Diferente fata de media lunii, cu interval de 95%:

- Dupa o zi ploioasa (fata de una uscata): -3.5 ug/m3 in aceeasi zi, -3.1 dupa 1 zi,
  -1.2 dupa 2 zile; dupa 3-4 zile nu se mai vede efect.
- In zilele de sarbatoare legala (fata de zile de lucru): -2.2 ug/m3, dar doar 29 de date
  diferite; in zilele urmatoare nu se vede un efect clar.
- In weekend: diferenta mica si neclara in aceeasi zi.

Sunt asocieri observate, nu dovezi de cauzalitate.

## Limitari

- Doua statii apropiate, ambele de fond: nu putem compara zone diferite ale orasului.
- RO0065A nu are date orare valide in 2024.
- RO0229A are in 2025 valori mult sub RO0065A (raport 0.69); cauza nu e cunoscuta.
- Vremea vine din modele, iar datele PM2.5 recente nu sunt verificate de EEA.
- Varfurile de poluare (mai ales iarna) sunt subestimate.
- Cu mai multi ani de date, media lunara devine un baseline mai puternic, deci avantajul
  modelului la 3-4 zile e probabil mai mic decat in tabel.

## Rulare

    pip install -r requirements.txt
    python baselines.py      # baseline-uri
    python models.py         # Ridge, SVM si Random Forest (dureaza cateva minute)
    python eda.py            # analiza datelor, efectul ploii si al zilelor libere
    python experiments.py    # factorii incercati
    python predict.py 2026-01-15    # prognoza pornind de la o zi din test
    python grafice_raport.py        # graficele din raport (results/raport/)

`grafice_raport.py` citeste si `results/experiment_ani.csv`, inclus in repository.

Optional, cu descarcare de date:

    python collect_data.py   # reconstruieste datasetul (suprascrie CSV-ul)
    python experiment_ani.py # testul cu mai multi ani

Surse: European Environment Agency; meteo de la Open-Meteo.com (CC BY 4.0).
