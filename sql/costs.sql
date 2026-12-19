-- No ordering fee per unit is needed for comparisons at a fixed buy of 2,000.
WITH plans AS (
 SELECT sizes,requests,pack,policy,sum(stock) AS units,sum(served) AS filled,
        sum(shortage) AS missing,sum(surplus) AS left_over,
        sum(served*exception_rate) AS checks
 FROM allocation GROUP BY sizes,requests,pack,policy
), scenarios AS (
 SELECT p.*, u.*, checks*review_eur AS review_cost, sizes*setup_eur AS setup_cost,
        missing*miss_eur+left_over*left_eur AS inventory_cost
 FROM plans p CROSS JOIN assumptions u
), compare AS (
 SELECT *, review_cost+setup_cost+inventory_cost AS total
 FROM scenarios
)
SELECT sizes,requests,pack,policy,scenario,units,round(filled,3) AS served,
       round(100.0*filled/requests,3) AS fill_pct, round(missing,3) AS missed,
       round(left_over,3) AS leftover, round(checks,3) AS reviews,
       round(review_cost,2) AS review_cost, round(setup_cost,2) AS setup_cost,
       round(inventory_cost,2) AS imbalance_cost,round(total,2) AS cost,
       row_number() OVER(PARTITION BY requests,pack,policy,scenario ORDER BY total,sizes) AS cost_rank,
       round(max(CASE WHEN sizes=4 THEN total END) OVER(
         PARTITION BY requests,pack,policy,scenario)-total,2) AS saving_vs_four
FROM compare ORDER BY scenario,requests,pack,policy,sizes;
