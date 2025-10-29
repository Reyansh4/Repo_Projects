-- sql/crm_ab_test.sql
-- Basic A/B analysis for CRM campaigns: conversion rate per variant

-- Conversion rate (response) by campaign and variant
SELECT
  campaign_id,
  campaign_name,
  variant,
  COUNT(*) AS total_sent,
  SUM(response) AS total_responses,
  ROUND( CAST(SUM(response) AS FLOAT) / COUNT(*), 4) AS response_rate
FROM crm_campaigns
GROUP BY campaign_id, campaign_name, variant
ORDER BY campaign_id, variant;

-- Lift between treatment and control (joined)
WITH agg AS (
  SELECT
    campaign_id,
    variant,
    COUNT(*) AS n,
    SUM(response) AS responses,
    ROUND(SUM(response)*1.0/COUNT(*), 6) AS rate
  FROM crm_campaigns
  GROUP BY campaign_id, variant
)
SELECT
  a.campaign_id,
  a.rate AS control_rate,
  b.rate AS treatment_rate,
  ROUND((b.rate - a.rate) / NULLIF(a.rate,0), 4) AS relative_lift
FROM agg a
JOIN agg b
  ON a.campaign_id = b.campaign_id
  AND a.variant = 'control'
  AND b.variant = 'treatment';

-- NOTE: for statistical significance use Python/R to run a two-proportion z-test on counts:
-- where control: successes = a.responses, n = a.n ; treatment: successes = b.responses, n = b.n
