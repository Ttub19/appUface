-- PDPA consent log (the backend also creates this table on startup via create_all).
CREATE TABLE IF NOT EXISTS consent_records (
    id UUID PRIMARY KEY,
    user_id UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    purpose VARCHAR(40) NOT NULL,
    granted BOOLEAN NOT NULL,
    version INTEGER NOT NULL,
    source VARCHAR(255),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_consent_records_user_id ON consent_records(user_id);
CREATE INDEX IF NOT EXISTS ix_consent_records_created_at ON consent_records(created_at);
