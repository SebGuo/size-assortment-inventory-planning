WITH validation AS (
 SELECT sizes, sum(training) AS training, sum(validation) AS holdout,
        sum(exceptions) AS exceptions,
        round(100.0*sum(exceptions)/sum(validation),3) AS outside_pct,
        round(sum(waist_abs_sum)/sum(validation),4) AS waist_mae,
        round(sum(chest_abs_sum)/sum(validation),4) AS chest_mae,
        round(sum(sleeve_abs_sum)/sum(validation),4) AS sleeve_mae
 FROM bands GROUP BY sizes
)
SELECT v.*, round(lag(outside_pct) OVER (ORDER BY sizes)-outside_pct,3) AS gain_pp,
       s.silhouette, s.init_min_ari, s.init_mean_ari, s.unscaled_ari
FROM validation v JOIN stability s USING(sizes) ORDER BY sizes;
