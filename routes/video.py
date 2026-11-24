import os
import threading
from flask import Blueprint, render_template, request, jsonify, current_app, send_from_directory
from werkzeug.utils import secure_filename
from database.db import create_session, get_settings

video_bp = Blueprint('video', __name__)

def allowed_file(filename, allowed_extensions):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

@video_bp.route('/video-analysis')
def index():
    settings = get_settings()
    return render_template('video_analysis.html', settings=settings)

@video_bp.route('/api/upload-video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'success': False, 'message': 'No video file part'}), 400
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No selected file'}), 400

    config = current_app.config['APP_CONFIG']
    if file and allowed_file(file.filename, config.ALLOWED_EXTENSIONS):
        filename = secure_filename(file.filename)
        save_path = os.path.join(config.UPLOAD_FOLDER, filename)
        file.save(save_path)
        
        # Create session in DB
        session_id = create_session(source_type='video', source_name=filename)

        return jsonify({
            'success': True,
            'message': 'Video uploaded successfully',
            'filename': filename,
            'session_id': session_id,
            'preview_url': f'/uploads/{filename}'
        })

    return jsonify({'success': False, 'message': 'Unsupported video format'}), 400

@video_bp.route('/api/process-video', methods=['POST'])
def process_video():
    data = request.get_json() or {}
    filename = data.get('filename')
    session_id = data.get('session_id')
    signal_state = data.get('signal_state', 'RED')
    stop_line_ratio = data.get('stop_line_ratio', 0.65)
    permitted_dir = data.get('permitted_dir', 'down')
    enable_ocr = data.get('enable_ocr', True)

    if not filename or not session_id:
        return jsonify({'success': False, 'message': 'Missing filename or session_id'}), 400

    config = current_app.config['APP_CONFIG']
    video_path = os.path.join(config.UPLOAD_FOLDER, filename)
    if not os.path.exists(video_path):
        return jsonify({'success': False, 'message': 'Video file not found on server'}), 404

    processor = current_app.config['VIDEO_PROCESSOR']
    processor.current_progress = 0.0

    # Process in thread to avoid HTTP timeout for long videos
    def run_job():
        processor.process_video_file(
            video_path=video_path,
            session_id=session_id,
            options={
                'signal_state': signal_state,
                'stop_line_ratio': stop_line_ratio,
                'permitted_dir': permitted_dir,
                'enable_ocr': enable_ocr
            }
        )

    t = threading.Thread(target=run_job)
    t.start()

    return jsonify({
        'success': True,
        'message': 'Video analysis initiated',
        'session_id': session_id
    })

@video_bp.route('/api/process-status')
def process_status():
    processor = current_app.config['VIDEO_PROCESSOR']
    return jsonify({
        'is_processing': processor.is_processing,
        'progress': processor.current_progress,
        'latest_violations': processor.latest_violations[-5:]
    })

@video_bp.route('/uploads/<filename>')
def serve_upload(filename):
    config = current_app.config['APP_CONFIG']
    return send_from_directory(config.UPLOAD_FOLDER, filename)

@video_bp.route('/processed/<filename>')
def serve_processed(filename):
    config = current_app.config['APP_CONFIG']
    return send_from_directory(config.PROCESSED_FOLDER, filename)
