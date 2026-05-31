-- models/fct_daily_weather.sql
-- Fact table: one row per station per day with all weather metrics
-- Materialized as table in Redshift for dashboard performance

{{
    config(
        materialized='table',
        dist='station_id',
        sort=['observation_date', 'station_id'],
        tags=['weather', 'daily', 'core']
    )
}}

WITH staged AS (
    SELECT * FROM {{ ref('stg_weather_readings') }}
),

stations AS (
    SELECT * FROM {{ ref('dim_stations') }}
),

enriched AS (
    SELECT
        s.station_key,
        s.station_id,
        s.city,
        s.region,
        s.lat,
        s.lon,
        s.elevation_ft,

        r.observation_date,
        EXTRACT(YEAR  FROM r.observation_date)::INT  AS observation_year,
        EXTRACT(MONTH FROM r.observation_date)::INT  AS observation_month,
        EXTRACT(DOY   FROM r.observation_date)::INT  AS day_of_year,
        TO_CHAR(r.observation_date, 'YYYY-MM')       AS year_month,

        CASE
            WHEN EXTRACT(MONTH FROM r.observation_date) IN (12,1,2) THEN 'Winter'
            WHEN EXTRACT(MONTH FROM r.observation_date) IN (3,4,5)  THEN 'Spring'
            WHEN EXTRACT(MONTH FROM r.observation_date) IN (6,7,8)  THEN 'Summer'
            ELSE 'Fall'
        END AS season,

        -- Temperature (°F)
        r.tmax_f,
        r.tmin_f,
        r.tavg_f,
        r.tmax_f - r.tmin_f                          AS temp_range_f,

        -- 7-day rolling averages (window functions on Redshift)
        AVG(r.tmax_f) OVER (
            PARTITION BY r.station_id
            ORDER BY r.observation_date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS tmax_7day_avg,

        AVG(r.tmin_f) OVER (
            PARTITION BY r.station_id
            ORDER BY r.observation_date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS tmin_7day_avg,

        -- 30-day rolling averages
        AVG(r.tmax_f) OVER (
            PARTITION BY r.station_id
            ORDER BY r.observation_date
            ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ) AS tmax_30day_avg,

        -- Precipitation (inches)
        COALESCE(r.prcp_in, 0)                       AS prcp_in,
        COALESCE(r.snow_in, 0)                       AS snow_in,

        SUM(COALESCE(r.prcp_in, 0)) OVER (
            PARTITION BY r.station_id
            ORDER BY r.observation_date
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ) AS prcp_7day_total,

        -- Wind (mph)
        r.wind_mph,

        -- Degree days (base 65°F)
        GREATEST(65 - r.tavg_f, 0)                   AS hdd,  -- heating
        GREATEST(r.tavg_f - 65, 0)                   AS cdd,  -- cooling

        -- Anomaly flags
        CASE
            WHEN ABS(r.tmax_f - AVG(r.tmax_f) OVER (
                PARTITION BY r.station_id, EXTRACT(MONTH FROM r.observation_date)
            )) > 3 * STDDEV(r.tmax_f) OVER (
                PARTITION BY r.station_id, EXTRACT(MONTH FROM r.observation_date)
            ) THEN TRUE ELSE FALSE
        END AS is_tmax_anomaly,

        CASE
            WHEN r.prcp_in > PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY r.prcp_in) OVER (
                PARTITION BY r.station_id, EXTRACT(MONTH FROM r.observation_date)
            ) THEN TRUE ELSE FALSE
        END AS is_prcp_extreme,

        -- Record flags (all-time for station)
        CASE WHEN r.tmax_f = MAX(r.tmax_f) OVER (PARTITION BY r.station_id) THEN TRUE ELSE FALSE END AS is_alltime_tmax,
        CASE WHEN r.tmin_f = MIN(r.tmin_f) OVER (PARTITION BY r.station_id) THEN TRUE ELSE FALSE END AS is_alltime_tmin,
        CASE WHEN r.prcp_in = MAX(r.prcp_in) OVER (PARTITION BY r.station_id) THEN TRUE ELSE FALSE END AS is_alltime_prcp,

        CURRENT_TIMESTAMP AS dbt_updated_at

    FROM staged r
    INNER JOIN stations s USING (station_id)
    WHERE r.observation_date IS NOT NULL
      AND r.tmax_f BETWEEN -20 AND 130
      AND r.tmin_f BETWEEN -30 AND 120
)

SELECT * FROM enriched
