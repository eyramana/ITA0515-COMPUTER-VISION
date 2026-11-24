from flask import Blueprint, render_template, jsonify
from database.db import get_dashboard_stats

dashboard_bp = Blueprint('dashboard', __name__)

@dashboard_bp.route('/')
@dashboard_bp.route('/dashboard')
def index():
    stats = get_dashboard_stats()
    return render_template('dashboard.html', stats=stats)

@dashboard_bp.route('/api/stats')
def api_stats():
    stats = get_dashboard_stats()
    return jsonify({'success': True, 'data': stats})
