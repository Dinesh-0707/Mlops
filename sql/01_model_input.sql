-- raw_customers -> model_input: the table the model expects.
-- total_charges is filled the same way the API fills it when a caller omits it.
DROP VIEW IF EXISTS model_input;
CREATE VIEW model_input AS
SELECT
    tenure_months,
    monthly_charges,
    COALESCE(total_charges, ROUND(monthly_charges * tenure_months, 2)) AS total_charges,
    support_tickets_90d,
    logins_30d,
    num_products,
    autopay,
    contract_type,
    payment_method,
    churn
FROM raw_customers;
