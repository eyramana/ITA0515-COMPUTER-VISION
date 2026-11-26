import csv
import io
from flask import Blueprint, render_template, request, jsonify, Response, current_app, send_from_directory
from database.db import get_all_violations, update_violation_status, get_dashboard_stats, get_settings, update_setting

violations_bp = Blueprint('violations', __name__)

@violations_bp.route('/violations')
def index():
    violation_type = request.args.get('type', 'All')
    status = request.args.get('status', 'All')
    date_filter = request.args.get('date', '')
    search = request.args.get('search', '')

    violations = get_all_violations(
        violation_type=violation_type,
        status=status,
        date_filter=date_filter,
        search=search,
        limit=200
    )
    return render_template('violations.html', violations=violations,
                           current_type=violation_type, current_status=status,
                           current_date=date_filter, current_search=search)

@violations_bp.route('/api/violations/update-status', methods=['POST'])
def update_status():
    data = request.get_json() or {}
    violation_id = data.get('violation_id')
    new_status = data.get('status')
    if not violation_id or not new_status:
        return jsonify({'success': False, 'message': 'Missing parameters'}), 400

    update_violation_status(violation_id, new_status)
    return jsonify({'success': True, 'message': f'Status updated to {new_status}'})

@violations_bp.route('/export-csv')
def export_csv():
    violations = get_all_violations(limit=1000)
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        'Violation ID', 'Vehicle ID', 'Tracking ID', 'Vehicle Type',
        'Registration Number', 'Violation Category', 'Confidence',
        'Timestamp', 'Review Status', 'Video Source', 'Evidence Image', 'Reasoning Details'
    ])

    for v in violations:
        writer.writerow([
            v['violation_id'],
            v['vehicle_id'],
            v['tracking_id'],
            v['vehicle_type'],
            v['registration_number'],
            v['violation_type'],
            f"{v['confidence']:.2f}",
            v['timestamp'],
            v['review_status'],
            v['video_source'],
            v['evidence_image'],
            v.get('details', '')
        ])

    output.seek(0)
    return Response(
        output,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=traffic_violations_export.csv"}
    )

@violations_bp.route('/analytics')
def analytics():
    stats = get_dashboard_stats()
    return render_template('analytics.html', stats=stats)

@violations_bp.route('/settings', methods=['GET', 'POST'])
def settings():
    if request.method == 'POST':
        for key in ['red_light_line_y', 'traffic_light_state', 'wrong_way_direction', 'plate_ocr_enabled', 'min_confidence']:
            if key in request.form:
                update_setting(key, request.form[key])
    current_settings = get_settings()
    return render_template('settings.html', settings=current_settings)
