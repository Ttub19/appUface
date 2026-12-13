-- Landmark proportions (3D) + head pose stored with a saved scan (see app/schemas.py ScanMeasurements).
-- The backend also adds this column on startup (app/main.py), so running this by hand is optional.
ALTER TABLE IF EXISTS face_analytics ADD COLUMN IF NOT EXISTS measurements JSONB;
