-- Database Schema for AI-Based Traffic Violation Detection System

CREATE TABLE IF NOT EXISTS vehicles (
    vehicle_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tracking_id INTEGER,
    vehicle_type TEXT NOT NULL,
    registration_number TEXT DEFAULT 'UNREGISTERED',
    first_detected TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_detected TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS violations (
    violation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    vehicle_id INTEGER,
    tracking_id INTEGER,
    violation_type TEXT NOT NULL,  -- 'Helmet Violation', 'Triple Riding', 'Red Light Violation', 'Wrong-Way Driving'
    confidence REAL DEFAULT 0.0,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    evidence_image TEXT NOT NULL,
    video_source TEXT DEFAULT 'Uploaded Video',
    review_status TEXT DEFAULT 'Pending', -- 'Pending', 'Verified', 'Dismissed', 'Uncertain'
    registration_number TEXT DEFAULT 'UNREGISTERED',
    vehicle_type TEXT DEFAULT 'Unknown',
    details TEXT DEFAULT '',
    FOREIGN KEY (vehicle_id) REFERENCES vehicles(vehicle_id)
);

CREATE TABLE IF NOT EXISTS detection_sessions (
    session_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_type TEXT NOT NULL,      -- 'video' or 'webcam' or 'stream'
    source_name TEXT NOT NULL,
    start_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    end_time TIMESTAMP,
    vehicles_detected INTEGER DEFAULT 0,
    violations_detected INTEGER DEFAULT 0,
    processed_video_path TEXT
);

CREATE TABLE IF NOT EXISTS system_settings (
    setting_key TEXT PRIMARY KEY,
    setting_value TEXT NOT NULL
);

-- Seed initial settings
INSERT OR IGNORE INTO system_settings (setting_key, setting_value) VALUES 
('red_light_line_y', '0.65'),
('traffic_light_state', 'RED'),
('wrong_way_direction', 'down'),
('plate_ocr_enabled', 'true'),
('min_confidence', '0.35');
