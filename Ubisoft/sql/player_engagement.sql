-- sql/player_engagement.sql
-- Queries to compute core engagement KPIs: DAU, MAU, sessions per user, avg session length

-- 1) Sessions with parsed dates (example for SQLite/Postgres)
-- Replace table names if loading CSVs into a DB; column types may need adjusting.

-- Daily Active Users (DAU)
SELECT
  date(session_start) AS day,
  COUNT(DISTINCT player_id) AS dau,
  COUNT(session_id) AS sessions,
  ROUND(AVG(julianday(session_end) - julianday(session_start)) * 24 * 60, 2) AS avg_session_minutes
FROM sessions
GROUP BY date(session_start)
ORDER BY day;

-- Monthly Active Users (MAU) for last 30 days (rolling)
-- For DBs with window functions, you can compute rolling MAU; here's a simple monthly aggregation:
SELECT
  strftime('%Y-%m', session_start) AS month,
  COUNT(DISTINCT player_id) AS mau
FROM sessions
GROUP BY 1
ORDER BY 1;

-- Sessions per user in a time window (e.g., last 30 days)
SELECT
  player_id,
  COUNT(*) AS sessions_last_30d
FROM sessions
WHERE date(session_start) >= date('now','-30 day')
GROUP BY player_id
ORDER BY sessions_last_30d DESC
LIMIT 50;
