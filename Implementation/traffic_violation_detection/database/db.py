import sqlite3
import os
from datetime import datetime

DATABASE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'database', 'traffic_violations.db')
SCHEMA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'schema.sql')

def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    conn = get_db_connection()
    with open(SCHEMA_PATH, 'r') as f:
        conn.executescript(f.read())
    # Ensure details column exists if upgraded from previous schema
    cursor = conn.cursor()
    cursor.execute("PRAGMA table_info(violations)")
    cols = [r['name'] for r in cursor.fetchall()]
    if 'details' not in cols:
        cursor.execute("ALTER TABLE violations ADD COLUMN details TEXT DEFAULT ''")
    conn.commit()
    conn.close()

# Vehicle Queries
def record_vehicle(tracking_id, vehicle_type, registration_number='UNREGISTERED'):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        SELECT vehicle_id FROM vehicles WHERE tracking_id = ?
    ''', (tracking_id,))
    row = cursor.fetchone()
    if row:
        vehicle_id = row['vehicle_id']
        cursor.execute('''
            UPDATE vehicles SET last_detected = CURRENT_TIMESTAMP,
                                registration_number = CASE WHEN ? != 'UNREGISTERED' AND ? != 'Number Plate Not Recognized' THEN ? ELSE registration_number END
            WHERE vehicle_id = ?
        ''', (registration_number, registration_number, registration_number, vehicle_id))
    else:
        cursor.execute('''
            INSERT INTO vehicles (tracking_id, vehicle_type, registration_number)
            VALUES (?, ?, ?)
        ''', (tracking_id, vehicle_type, registration_number))
        vehicle_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return vehicle_id

# Violation Queries
def record_violation(tracking_id, violation_type, confidence, evidence_image, video_source='Uploaded Video', registration_number='UNREGISTERED', vehicle_type='Unknown', review_status='Pending', details=''):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Check duplicate violation for same tracking_id and violation_type in this video/session source
    cursor.execute('''
        SELECT violation_id FROM violations 
        WHERE tracking_id = ? AND violation_type = ? AND video_source = ?
    ''', (tracking_id, violation_type, video_source))
    existing = cursor.fetchone()
    if existing:
        conn.close()
        return existing['violation_id']
    
    # Find matching vehicle_id if exists
    cursor.execute('SELECT vehicle_id FROM vehicles WHERE tracking_id = ?', (tracking_id,))
    veh = cursor.fetchone()
    vehicle_id = veh['vehicle_id'] if veh else None

    cursor.execute('''
        INSERT INTO violations (vehicle_id, tracking_id, violation_type, confidence, evidence_image, video_source, registration_number, vehicle_type, review_status, details)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (vehicle_id, tracking_id, violation_type, confidence, evidence_image, video_source, registration_number, vehicle_type, review_status, details))
    violation_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return violation_id

def get_all_violations(violation_type=None, date_filter=None, search=None, status=None, limit=100, offset=0):
    conn = get_db_connection()
    cursor = conn.cursor()
    query = "SELECT * FROM violations WHERE 1=1"
    params = []

    if violation_type and violation_type != 'All':
        query += " AND violation_type = ?"
        params.append(violation_type)
    if date_filter:
        query += " AND date(timestamp) = date(?)"
        params.append(date_filter)
    if search:
        query += " AND (registration_number LIKE ? OR vehicle_type LIKE ? OR tracking_id LIKE ?)"
        s = f"%{search}%"
        params.extend([s, s, s])
    if status and status != 'All':
        query += " AND review_status = ?"
        params.append(status)

    query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
    params.extend([limit, offset])

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def update_violation_status(violation_id, new_status):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('UPDATE violations SET review_status = ? WHERE violation_id = ?', (new_status, violation_id))
    conn.commit()
    conn.close()

def get_dashboard_stats():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) as total FROM vehicles")
    total_vehicles = cursor.fetchone()['total']

    cursor.execute("SELECT COUNT(*) as total FROM violations")
    total_violations = cursor.fetchone()['total']

    cursor.execute("SELECT COUNT(*) as cnt FROM violations WHERE violation_type = 'Helmet Violation'")
    helmet_violations = cursor.fetchone()['cnt']

    cursor.execute("SELECT COUNT(*) as cnt FROM violations WHERE violation_type = 'Triple Riding'")
    triple_riding = cursor.fetchone()['cnt']

    cursor.execute("SELECT COUNT(*) as cnt FROM violations WHERE violation_type = 'Red Light Violation'")
    red_light = cursor.fetchone()['cnt']

    cursor.execute("SELECT COUNT(*) as cnt FROM violations WHERE violation_type = 'Wrong-Way Driving'")
    wrong_way = cursor.fetchone()['cnt']

    # Recent violations (last 8)
    cursor.execute("SELECT * FROM violations ORDER BY timestamp DESC LIMIT 8")
    recent_violations = [dict(r) for r in cursor.fetchall()]

    # Daily trends (last 7 days)
    cursor.execute('''
        SELECT date(timestamp) as day, COUNT(*) as count 
        FROM violations 
        GROUP BY date(timestamp) 
        ORDER BY day DESC LIMIT 7
    ''')
    daily_trends = [dict(r) for r in cursor.fetchall()]

    # Vehicle type breakdown
    cursor.execute('''
        SELECT vehicle_type, COUNT(*) as count 
        FROM violations 
        GROUP BY vehicle_type
    ''')
    vehicle_types = [dict(r) for r in cursor.fetchall()]

    conn.close()
    return {
        'total_vehicles': total_vehicles,
        'total_violations': total_violations,
        'helmet_violations': helmet_violations,
        'triple_riding': triple_riding,
        'red_light': red_light,
        'wrong_way': wrong_way,
        'recent_violations': recent_violations,
        'daily_trends': daily_trends,
        'vehicle_types': vehicle_types
    }

# Session Management
def create_session(source_type, source_name):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO detection_sessions (source_type, source_name, start_time)
        VALUES (?, ?, CURRENT_TIMESTAMP)
    ''', (source_type, source_name))
    sid = cursor.lastrowid
    conn.commit()
    conn.close()
    return sid

def update_session(session_id, vehicles_detected, violations_detected, processed_video_path=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        UPDATE detection_sessions 
        SET end_time = CURRENT_TIMESTAMP,
            vehicles_detected = ?,
            violations_detected = ?,
            processed_video_path = COALESCE(?, processed_video_path)
        WHERE session_id = ?
    ''', (vehicles_detected, violations_detected, processed_video_path, session_id))
    conn.commit()
    conn.close()

# Settings
def get_settings():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT setting_key, setting_value FROM system_settings")
    rows = cursor.fetchall()
    conn.close()
    return {r['setting_key']: r['setting_value'] for r in rows}

def update_setting(key, value):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("INSERT OR REPLACE INTO system_settings (setting_key, setting_value) VALUES (?, ?)", (key, str(value)))
    conn.commit()
    conn.close()
