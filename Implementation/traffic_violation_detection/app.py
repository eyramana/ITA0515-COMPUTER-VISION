import os
from flask import Flask, send_from_directory
from flask_cors import CORS
from config import Config
from database.db import init_db
from detection.video_processor import VideoProcessor
from detection.live_stream import LiveStreamManager
from routes.dashboard import dashboard_bp
from routes.video import video_bp
from routes.live import live_bp
from routes.violations import violations_bp

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)
    CORS(app)

    # Initialize SQLite Database tables
    init_db()

    # Shared Video and Stream Processor Instances
    video_processor = VideoProcessor(Config)
    live_stream_mgr = LiveStreamManager(video_processor)

    app.config['APP_CONFIG'] = Config
    app.config['VIDEO_PROCESSOR'] = video_processor
    app.config['LIVE_STREAM_MGR'] = live_stream_mgr

    # Register Blueprints
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(video_bp)
    app.register_blueprint(live_bp)
    app.register_blueprint(violations_bp)

    # Static evidence delivery
    @app.route('/static/evidence/<filename>')
    def serve_evidence(filename):
        return send_from_directory(Config.EVIDENCE_FOLDER, filename)

    return app

app = create_app()

if __name__ == '__main__':
    print("=" * 65)
    print("AI-Based Traffic Violation Detection System (TrafficAI)")
    print("Computer Vision & Deep Learning Capstone Platform")
    print("Running at: http://127.0.0.1:5000")
    print("=" * 65)
    app.run(host='0.0.0.0', port=5000, debug=True)
