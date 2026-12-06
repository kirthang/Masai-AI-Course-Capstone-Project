-- Q1: successful recharge revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue_inr,
    AVG(r.amount_inr) AS average_recharge_inr,
    COUNT(DISTINCT r.subscriber_id) AS unique_subscribers
FROM recharges AS r
INNER JOIN subscribers AS s ON r.subscriber_id = s.subscriber_id
INNER JOIN plans AS p ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue_inr DESC;

-- Q2: subscribers who have never successfully recharged
SELECT
    s.subscriber_id,
    s.tenure_months
FROM subscribers AS s
LEFT JOIN recharges AS r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL
ORDER BY s.subscriber_id;

-- Q3: successful-recharge rankings within each city
WITH subscriber_totals AS (
    SELECT
        s.subscriber_id,
        s.city,
        SUM(r.amount_inr) AS total_successful_recharge_inr
    FROM subscribers AS s
    INNER JOIN recharges AS r ON s.subscriber_id = r.subscriber_id
    WHERE r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    subscriber_id,
    city,
    total_successful_recharge_inr,
    RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC
    ) AS revenue_rank,
    DENSE_RANK() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC
    ) AS revenue_dense_rank,
    ROW_NUMBER() OVER (
        PARTITION BY city
        ORDER BY total_successful_recharge_inr DESC, subscriber_id
    ) AS revenue_row_number
FROM subscriber_totals
ORDER BY city, revenue_row_number;

-- Q4: TP00010 successful recharges and their running total
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_total_inr
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND status = 'success'
ORDER BY recharge_date, recharge_id;
