-- Number of rows breaking each rule in churn/validation.py. All zeros means the table is usable.
SELECT 'tenure_months' AS column_name,
       COUNT(*) FILTER (WHERE tenure_months IS NULL OR tenure_months NOT BETWEEN 0 AND 120) AS bad_rows
FROM model_input
UNION ALL
SELECT 'monthly_charges',
       COUNT(*) FILTER (WHERE monthly_charges IS NULL OR monthly_charges NOT BETWEEN 0 AND 500)
FROM model_input
UNION ALL
SELECT 'total_charges',
       COUNT(*) FILTER (WHERE total_charges IS NULL OR total_charges NOT BETWEEN 0 AND 100000)
FROM model_input
UNION ALL
SELECT 'support_tickets_90d',
       COUNT(*) FILTER (WHERE support_tickets_90d IS NULL OR support_tickets_90d NOT BETWEEN 0 AND 100)
FROM model_input
UNION ALL
SELECT 'logins_30d',
       COUNT(*) FILTER (WHERE logins_30d IS NULL OR logins_30d NOT BETWEEN 0 AND 1000)
FROM model_input
UNION ALL
SELECT 'num_products',
       COUNT(*) FILTER (WHERE num_products IS NULL OR num_products NOT BETWEEN 1 AND 20)
FROM model_input
UNION ALL
SELECT 'autopay',
       COUNT(*) FILTER (WHERE autopay IS NULL OR autopay NOT IN (0, 1))
FROM model_input
UNION ALL
SELECT 'contract_type',
       COUNT(*) FILTER (WHERE contract_type IS NULL
                           OR contract_type NOT IN ('month-to-month', 'one-year', 'two-year'))
FROM model_input
UNION ALL
SELECT 'payment_method',
       COUNT(*) FILTER (WHERE payment_method IS NULL
                           OR payment_method NOT IN ('credit_card', 'bank_transfer', 'electronic_check', 'mailed_check'))
FROM model_input;
