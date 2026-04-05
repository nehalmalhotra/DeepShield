-- DeepShield Database Schema
-- Run: psql -U postgres -f schemas/init.sql

CREATE DATABASE deepshield;
\c deepshield;

-- Users table (Aadhaar-verified identities)
CREATE TABLE users (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    aadhaar_hash VARCHAR(64) NOT NULL UNIQUE,  -- hashed, never store raw Aadhaar
    name VARCHAR(255) NOT NULL,
    email VARCHAR(255) UNIQUE,
    is_enrolled BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP DEFAULT NOW(),
    updated_at TIMESTAMP DEFAULT NOW()
);

-- Behavioral baselines per user
CREATE TABLE baselines (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id) ON DELETE CASCADE,
    rppg_vector FLOAT[] NOT NULL,           -- rPPG signal embedding
    blink_pattern JSONB NOT NULL,           -- avg rate, variance, rhythm
    head_motion_vector FLOAT[] NOT NULL,    -- motion dynamics embedding
    lip_sync_vector FLOAT[] NOT NULL,       -- audio-visual sync signature
    face_geometry FLOAT[] NOT NULL,         -- facial landmark distances
    created_at TIMESTAMP DEFAULT NOW(),
    version INTEGER DEFAULT 1
);

-- Sessions (video conference rooms)
CREATE TABLE sessions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    room_id VARCHAR(255) NOT NULL UNIQUE,
    created_by UUID REFERENCES users(id),
    created_at TIMESTAMP DEFAULT NOW(),
    ended_at TIMESTAMP
);

-- Per-participant real-time scores
CREATE TABLE participant_scores (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id UUID REFERENCES sessions(id) ON DELETE CASCADE,
    user_id UUID REFERENCES users(id),
    timestamp TIMESTAMP DEFAULT NOW(),
    suspicion_score FLOAT NOT NULL,         -- 0.0 (safe) to 1.0 (deepfake)
    anomaly_flags JSONB,                    -- which signals triggered
    badge_status VARCHAR(20) DEFAULT 'not_certified'  -- certified | suspicious | not_certified
);

-- Audit log
CREATE TABLE audit_log (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES users(id),
    action VARCHAR(100) NOT NULL,
    metadata JSONB,
    created_at TIMESTAMP DEFAULT NOW()
);

-- Indexes
CREATE INDEX idx_baselines_user_id ON baselines(user_id);
CREATE INDEX idx_participant_scores_session ON participant_scores(session_id);
CREATE INDEX idx_participant_scores_timestamp ON participant_scores(timestamp);
