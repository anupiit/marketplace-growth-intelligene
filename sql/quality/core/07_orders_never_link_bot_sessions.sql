SELECT count(*) AS violations
FROM core.orders o JOIN core.sessions s ON s.session_id = o.session_id
WHERE s.is_bot_traffic;
