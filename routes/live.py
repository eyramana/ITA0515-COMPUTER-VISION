from flask import Blueprint, render_template, Response, request, jsonify, current_app
from database.db import get_settings

live_bp = Blueprint('live', __name__)

@live_bp.route('/live-monitoring')
def index():
    settings = get_settings()
    return render_template('live_monitoring.html', settings=settings)

@live_bp.route('/api/live/start', methods=['POST'])
def start_live():
    data = request.get_json() or {}
    source = data.get('source', 0)
    
    stream_mgr = current_app.config['LIVE_STREAM_MGR']
    success = stream_mgr.start(source)
    
    if success:
        return jsonify({'success': True, 'message': f'Live stream started on source: {source}'})
    else:
        return jsonify({'success': False, 'message': 'Unable to connect to camera source.'}), 400

@live_bp.route('/api/live/stop', methods=['POST'])
def stop_live():
    stream_mgr = current_app.config['LIVE_STREAM_MGR']
    stream_mgr.stop()
    return jsonify({'success': True, 'message': 'Live stream stopped.'})

@live_bp.route('/api/live/status')
def live_status():
    stream_mgr = current_app.config['LIVE_STREAM_MGR']
    return jsonify({
        'is_running': stream_mgr.is_running,
        'active_vehicles': stream_mgr.active_vehicles_count,
        'violations_count': stream_mgr.violations_count
    })

@live_bp.route('/live-feed')
def live_feed():
    stream_mgr = current_app.config['LIVE_STREAM_MGR']
    signal_state = request.args.get('signal_state', 'RED')
    stop_line = float(request.args.get('stop_line', 0.65))
    direction = request.args.get('direction', 'down')

    options = {
        'signal_state': signal_state,
        'stop_line_ratio': stop_line,
        'permitted_dir': direction,
        'enable_ocr': True
    }
    return Response(
        stream_mgr.generate_frames(options),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
