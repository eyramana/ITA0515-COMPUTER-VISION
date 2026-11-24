import os
import cv2
import numpy as np

def generate_sample_traffic_video(output_path, duration_sec=5, fps=25):
    """
    Generates an authentic synthetic road traffic video with:
    1. Multi-lane asphalt road with lane markings and crosswalk stop line
    2. Traffic signal indicator
    3. Vehicles moving downwards (one car crossing the stop line)
    4. Two-wheeler moving downwards
    5. One vehicle driving the wrong way (moving upwards)
    """
    width, height = 800, 480
    total_frames = int(duration_sec * fps)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Vehicle positions & trajectories
    car1_y = 50       # Moves down, crosses red line at y=300
    car2_wrong_y = 420 # Moves UP (Wrong way driving)
    moto_y = 20       # Moves down

    for frame_idx in range(total_frames):
        # Road Canvas (Dark Asphalt)
        frame = np.full((height, width, 3), (45, 48, 52), dtype=np.uint8)

        # Sidewalks
        cv2.rectangle(frame, (0, 0), (120, height), (90, 100, 105), -1)
        cv2.rectangle(frame, (width - 120, 0), (width, height), (90, 100, 105), -1)

        # Dashed Center Lane Dividers
        for y in range(0, height, 40):
            cv2.line(frame, (width // 2, y), (width // 2, y + 20), (255, 255, 255), 3)

        # Red Light Virtual Stop Line (y = 312, 65% of 480)
        stop_y = int(height * 0.65)
        cv2.line(frame, (120, stop_y), (width - 120, stop_y), (0, 0, 255), 4)
        cv2.putText(frame, "STOP LINE", (130, stop_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # Traffic Signal Light Box (Top Right)
        cv2.rectangle(frame, (width - 100, 20), (width - 40, 140), (20, 20, 20), -1)
        # Red lamp active
        cv2.circle(frame, (width - 70, 50), 15, (0, 0, 255), -1)
        # Yellow & Green off
        cv2.circle(frame, (width - 70, 85), 14, (30, 45, 45), -1)
        cv2.circle(frame, (width - 70, 115), 14, (30, 45, 30), -1)

        # 1. Car 1 (Normal lane, crossing stop line -> triggers Red Light violation)
        car1_y += 3
        c1_x1, c1_y1, c1_x2, c1_y2 = 200, car1_y, 290, car1_y + 110
        cv2.rectangle(frame, (c1_x1, c1_y1), (c1_x2, c1_y2), (180, 50, 40), -1)
        cv2.rectangle(frame, (c1_x1 + 10, c1_y1 + 15), (c1_x2 - 10, c1_y1 + 75), (230, 230, 240), -1) # Windshield
        # Plate on Car 1
        cv2.rectangle(frame, (c1_x1 + 20, c1_y2 - 18), (c1_x2 - 20, c1_y2 - 4), (255, 255, 255), -1)
        cv2.putText(frame, "DL01A1234", (c1_x1 + 22, c1_y2 - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 0, 0), 1)

        # 2. Car 2 (Driving UP against permitted 'down' direction -> triggers Wrong-Way violation)
        car2_wrong_y -= 4
        c2_x1, c2_y1, c2_x2, c2_y2 = 480, car2_wrong_y, 570, car2_wrong_y + 110
        cv2.rectangle(frame, (c2_x1, c2_y1), (c2_x2, c2_y2), (40, 140, 180), -1)
        cv2.rectangle(frame, (c2_x1 + 10, c2_y1 + 35), (c2_x2 - 10, c2_y1 + 95), (230, 230, 240), -1)
        cv2.rectangle(frame, (c2_x1 + 20, c2_y1 + 4), (c2_x2 - 20, c2_y1 + 18), (255, 255, 255), -1)
        cv2.putText(frame, "KA04C8821", (c2_x1 + 22, c2_y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (0, 0, 0), 1)

        # 3. Two-Wheeler Motorcycle (Right Lane)
        moto_y += 2
        m_x1, m_y1, m_x2, m_y2 = 330, moto_y, 380, moto_y + 90
        cv2.rectangle(frame, (m_x1 + 15, m_y1 + 20), (m_x2 - 15, m_y2), (30, 30, 30), -1)
        # Rider Head (Helmet evaluation test)
        cv2.circle(frame, (m_x1 + 25, m_y1 + 18), 12, (180, 140, 120), -1) # Bare head skin tone

        out.write(frame)

    out.release()
    print(f"Sample traffic video generated: {output_path} ({total_frames} frames)")

if __name__ == '__main__':
    video_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'uploads')
    sample_video_path = os.path.join(video_dir, 'sample_traffic.mp4')
    generate_sample_traffic_video(sample_video_path)
