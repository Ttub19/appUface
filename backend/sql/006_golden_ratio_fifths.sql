-- Horizontal golden-ratio scores (front-end overall score uses them since 2026-12).
-- The backend also adds these on startup (app/main.py), so running this by hand is optional.
ALTER TABLE IF EXISTS golden_ratio_results ADD COLUMN IF NOT EXISTS fifths_score DOUBLE PRECISION;
ALTER TABLE IF EXISTS golden_ratio_results ADD COLUMN IF NOT EXISTS mouth_nose_score DOUBLE PRECISION;
