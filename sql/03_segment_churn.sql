-- Where churn concentrates: contract type by tenure band.
SELECT
    contract_type,
    CASE
        WHEN tenure_months <= 6 THEN '01-06 months'
        WHEN tenure_months <= 24 THEN '07-24 months'
        ELSE '25+ months'
    END AS tenure_band,
    COUNT(*) AS customers,
    SUM(churn) AS churned,
    ROUND(AVG(churn), 4) AS churn_rate,
    ROUND(SUM(churn * monthly_charges), 2) AS monthly_revenue_lost
FROM model_input
GROUP BY contract_type, tenure_band
ORDER BY contract_type, tenure_band;
