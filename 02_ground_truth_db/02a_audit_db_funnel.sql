-- PROM06 Reproducible Data Funnel & Taxonomy Audit
SELECT schemaname, relname AS table_name, n_live_tup AS approx_rows,
       pg_size_pretty(pg_total_relation_size(relid)) AS total_size
FROM pg_stat_user_tables
WHERE schemaname IN ('local_deck', 'research')
ORDER BY pg_total_relation_size(relid) DESC;

SELECT origin_source, COUNT(*) AS row_count
FROM local_deck.ocean_financials_v2
GROUP BY origin_source
ORDER BY row_count DESC;

SELECT COUNT(DISTINCT datadeck_key) AS distinct_target_columns,
       COUNT(*) AS mapped_ixbrl_tags
FROM research.taxonomy_map_quantitative;

SELECT reltuples::bigint AS approx_raw_quant_rows
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = 'research' AND c.relname = 'ixbrl_quant_raw_tags_v2';
