-- sql/retention_segments.sql
-- Cohort retention analysis by weekly cohort.
-- Explanation:
-- 1) cohort_week = the ISO week when player joined
-- 2) activity_week = the ISO week of session
-- 3) week_diff = weeks since cohort
-- 4) retention matrix shows share of users active in each week since join

WITH player_cohort AS (
  SELECT
    player_id,
    date(join_date) AS join_date,
    strftime('%Y-%W', date(join_date)) AS cohort_week
  FROM players
),
session_week AS (
  SELECT
    player_id,
    date(session_start) AS session_date,
    strftime('%Y-%W', date(session_start)) AS activity_week
  FROM sessions
),
cohort_activity AS (
  SELECT
    pc.player_id,
    pc.cohort_week,
    sw.activity_week,
    ( (strftime('%s', sw.session_date) - strftime('%s', pc.join_date)) / 604800 ) AS week_diff
  FROM player_cohort pc
  JOIN session_week sw
    ON pc.player_id = sw.player_id
)
SELECT
  cohort_week,
  CAST(week_diff AS INTEGER) AS week_number,
  COUNT(DISTINCT player_id) AS active_users
FROM cohort_activity
WHERE week_diff >= 0
GROUP BY cohort_week, CAST(week_diff AS INTEGER)
ORDER BY cohort_week, week_number;

-- To convert to retention rates, get cohort sizes:
WITH cohort_size AS (
  SELECT cohort_week, COUNT(DISTINCT player_id) AS cohort_size
  FROM player_cohort
  GROUP BY cohort_week
), cohort_active AS (
  -- same as above
  SELECT
    pc.cohort_week,
    CAST( ( (strftime('%s', date(s.session_start)) - strftime('%s', pc.join_date))/604800 ) AS INTEGER) AS week_number,
    COUNT(DISTINCT s.player_id) AS active_users
  FROM players pc
  JOIN sessions s ON pc.player_id = s.player_id
  WHERE date(s.session_start) >= pc.join_date
  GROUP BY pc.cohort_week, week_number
)
SELECT
  ca.cohort_week,
  ca.week_number,
  ca.active_users,
  cs.cohort_size,
  ROUND( (1.0 * ca.active_users) / cs.cohort_size, 4) AS retention_rate
FROM cohort_active ca
JOIN cohort_size cs USING (cohort_week)
ORDER BY cohort_week, week_number;
