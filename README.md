[Sebastian Guo](https://github.com/SebGuo) &nbsp; / &nbsp; **A05** &nbsp; / &nbsp; Inventory strategy &nbsp; / &nbsp; [Case study](https://sebguo.github.io/cases/a05/) · [Portfolio](https://sebguo.github.io/)

# Size Assortment & Inventory Planning

**From K-means clustering to a 2,000-unit purchase plan**

**[Live dashboard ↗](https://sebguo.github.io/size-assortment-inventory-planning/)** · [All UPF cases](https://sebguo.github.io/upf-business-analytics/) · [Stock allocation](results/allocation.csv) · [Cost comparison](results/costs.csv) · [SQL model](sql/costs.sql)

Does a fifth size improve fit enough to cover extra setup and inventory costs?

**UPF-BSM · Practical Data Science, Lab 9** · 4,082 observations · Five size ranges · 360 planning cases · Python, scikit-learn and SQL

![Size assortment and expected inventory costs](preview.png)

## Executive summary

**Pilot four sizes in 50-unit packs.** With 2,000 units of stock and 2,000 requests, the proposed buy is 500, 550, 550 and 400 units in ascending waist order. Four bands have the lowest expected cost under the base assumptions. A real purchase decision needs order and fitting data.

| Evidence | Decision | What would change it |
|---|---|---|
| The fifth band reduces the share outside fit tolerances from 64.26% to 60.59%. The model nevertheless adds €305.74 of total cost. | Compare fit, handling and inventory together. | When setup falls from €600 to €200 per band, seven bands cost least among the options tested. |
| At four bands, service-first allocation fills 97.30% of requests, versus 96.17% for equal packs. | Test the proposed mix against an equal split. | Replace sample shares with observed size requests before ordering at scale. |
| Band 4 accounts for about 45.6 of 53.9 expected unfilled requests. | Validate demand in the largest-waist band first. | Different customer populations, seasonal demand or substitution can change the mix. |

## Business context and data sources

The original class exercise uses the [ANSUR II male measurement file](https://github.com/jocimarcan/antopometric-database/blob/master/ANSUR_II_MALE_Public.csv). [Reproduced lab counts](data/lab.csv) use the full sample, seed 42 and a single K-means start. The four groups contain 1,034, 1,081, 1,168 and 799 observations. The five groups contain 676, 913, 752, 1,127 and 614. Each fit redefines the groups, so matching size labels across solutions can mislead.

The independent extension separates training from evaluation, compares three through seven bands, checks sensitivity to initialisation and scaling, and turns the result into a constrained order. The sample is specific to male military personnel. Group membership is a planning proxy. No purchases, fit outcomes or returns were collected.

## Fit and stability

1. Convert height, waist, chest and sleeve measurements to centimetres and weight to kilograms. Hold out 817 records before fitting the scaler on 3,265 training records.
2. Fit each K-means candidate with 20 starts. Assign each validation observation to its nearest centre. Order bands by mean waist within each fit. These centres are measurement profiles, not garment patterns.
3. Flag a hypothetical fit review if waist or chest differs by more than 5 cm, or sleeve by more than 3 cm. Each case counts once. The parameters are illustrative.
4. Compare ten single starts with the 20-start partition. The adjusted Rand index measures agreement after allowing for arbitrary group names. The four-band minimum is 0.864. Without standardisation, agreement falls to 0.316. A physical fit trial should test the result.

The [fit summary](results/fit.csv) reports these checks alongside mean absolute measurement errors and silhouette scores. The validation sample informs selection. A separate population is needed for an unbiased deployment test.

## Inventory and financial assumptions

Training proportions determine the purchase split. For each demand level, expected filled units per band equal the expectation of the smaller of stock and binomial demand. The model fixes total requests and uses each band's marginal probability. Linearity of expectation permits summing expected fills across bands.

The service-first policy starts with one pack per band. It places each remaining pack where the next pack adds most expected fills. This works because marginal fills decrease with stock and packs are equally sized. The equal policy distributes any remaining full packs to the most common training bands.

The model then scores both fixed allocations against the held-out mix. The scenario cost combines four terms.

| Cost driver | Base assumption |
|---|---:|
| Setup per band | €600 |
| Review per filled unit outside tolerance | €10 |
| Unfilled request | €18 |
| Leftover unit | €4 |

Review probability is the held-out exception share for that band. Within a band, fulfilment is assumed independent of fit. Inventory is fixed at 2,000 units, so a common purchase price cancels. No substitutions, replenishment or transfers are assumed. Expected values can be fractional. Cost ranking compares assortments within each policy. Pack allocations maximise service under the training mix, with no guarantee of minimum total cost.

[Assumptions](data/assumptions.csv) · [Band-level inputs](data/bands.csv) · [SQL fit checks](sql/fit.sql) · [Allocation code](build.py)

## Reproduce

Open the downloaded **index.html** directly in a browser. Use Python 3.12 in a fresh virtual environment to rebuild the stock plan from aggregate inputs.

~~~sh
python -m pip install -r requirements.txt
python build.py
python -m unittest -v
~~~

To refit the clusters locally, use the linked course CSV. The repository excludes raw body measurements and individual assignments.

~~~sh
python -m pip install -r training-requirements.txt
python train.py /path/to/ANSUR_II_MALE_Public.csv
python build.py
python -m unittest -v
~~~

---

Personal portfolio by Sebastian Guo · MSc in Management, Business Analytics · UPF Barcelona School of Management. The school mark identifies the academic context. This is an independent presentation of the work.
