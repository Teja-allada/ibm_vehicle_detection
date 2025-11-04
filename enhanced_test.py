
from ultralytics import YOLO
import cv2
import cvzone
import math
import numpy as np
from sort_enhanced import SortEnhanced
from datetime import datetime
import json
import time
import pandas as pd
from collections import defaultdict
import os
from calibration import AutoCalibrator
from data_export import DataExporter

class TrafficMonitor:
    def __init__(self, video_source, model_path='yolo11n.pt', class_file='coco.names'):
        # Initialize core components
        self.load_classes(class_file)
        self.model = YOLO(model_path)
        self.tracker = SortEnhanced(max_age=30, min_hits=3, iou_threshold=0.3)
        self.cap = cv2.VideoCapture(video_source)

        # Video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Initialize tracking variables
        self.total_count = []
        self.vehicle_positions = {}
        self.vehicle_info = {}
        self.vehicle_entry_times = {}
        self.class_counts = defaultdict(int)
        self.hourly_counts = defaultdict(lambda: defaultdict(int))

        # Detection settings
        self.conf_threshold = 0.3
        self.lane_coordinates = self.calculate_lane_coordinates()

        # Auto-calibration system
        self.calibrator = AutoCalibrator()
        self.is_calibrated = False
        self.pixels_per_meter = 30  # Default fallback

        # Data export system
        self.data_exporter = DataExporter()

        # Initialize analytics
        self.start_time = time.time()
        self.processing_times = []
        self.frame_count = 0

        # Recording setup
        self.setup_video_writer()

        print("🚗 Enhanced Vehicle Recognition System Initialized")
        print(f"📹 Video Resolution: {self.frame_width}x{self.frame_height}")
        print(f"⚡ FPS: {self.fps}")

    def load_classes(self, class_file):
        """Load COCO class names"""
        with open(class_file, "r") as f:
            self.classNames = [line.strip() for line in f.readlines()]
        self.vehicle_classes = ["car", "truck", "bus", "motorbike"]

    def calculate_lane_coordinates(self):
        """Calculate lane coordinates based on frame size"""
        return [
            int(self.frame_width * 0.1),  # x1
            int(self.frame_height * 0.6), # y1
            int(self.frame_width * 0.9),  # x2
            int(self.frame_height * 0.6)  # y2
        ]

    def setup_video_writer(self):
        """Initialize video writer for recording"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f'enhanced_traffic_recording_{timestamp}.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.video_writer = cv2.VideoWriter(
            output_path, fourcc, self.fps,
            (self.frame_width, self.frame_height)
        )
        print(f"📽️ Recording to: {output_path}")

    def auto_calibrate(self, detections, frame):
        """Perform automatic calibration using car dimensions"""
        if not self.is_calibrated and len(detections) > 0:
            # Find car detections for calibration
            car_detections = []
            for detection in detections:
                if detection['class'] == 'car':
                    car_detections.append(detection)

            if len(car_detections) >= 3:  # Need multiple cars for better accuracy
                calibration_result = self.calibrator.calibrate_from_vehicles(car_detections)
                if calibration_result:
                    self.pixels_per_meter = calibration_result
                    self.is_calibrated = True
                    print(f"🎯 Auto-calibration successful: {self.pixels_per_meter:.2f} pixels/meter")

                    # Add calibration info to frame
                    cv2.putText(frame, "CALIBRATED", (self.frame_width - 150, 30), 
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    def extract_kalman_velocity(self, track_id):
        """Extract velocity from Kalman filter state"""
        return self.tracker.get_velocity(track_id)

    def calculate_speed_from_velocity(self, velocity_pixels_per_frame):
        """Convert Kalman velocity to real-world speed"""
        if velocity_pixels_per_frame is None:
            return 0

        # Convert pixel velocity to meters per second
        velocity_mps = (velocity_pixels_per_frame / self.pixels_per_meter) * self.fps

        # Convert to km/h
        speed_kmh = velocity_mps * 3.6

        # Limit unrealistic values
        return min(max(speed_kmh, 0), 150)

    def draw_enhanced_analytics(self, frame):
        """Draw comprehensive analytics overlay"""
        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (350, 250), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        # Title
        cv2.putText(frame, "ENHANCED TRAFFIC MONITOR", (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        y_offset = 60

        # Vehicle counts
        cv2.putText(frame, f"Total Vehicles: {len(self.total_count)}", 
                   (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        for vehicle_class in self.vehicle_classes:
            y_offset += 25
            count = self.class_counts[vehicle_class]
            cv2.putText(frame, f"{vehicle_class.title()}: {count}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        # Calibration status
        y_offset += 30
        calib_text = "CALIBRATED" if self.is_calibrated else "AUTO-CALIBRATING..."
        calib_color = (0, 255, 0) if self.is_calibrated else (0, 255, 255)
        cv2.putText(frame, calib_text, (20, y_offset), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, calib_color, 2)

        if self.is_calibrated:
            y_offset += 20
            cv2.putText(frame, f"Pixels/meter: {self.pixels_per_meter:.1f}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Performance stats
        y_offset += 25
        if self.processing_times:
            avg_time = sum(self.processing_times[-30:]) / len(self.processing_times[-30:])
            fps_actual = 1.0 / avg_time if avg_time > 0 else 0
            cv2.putText(frame, f"Processing FPS: {fps_actual:.1f}", 
                       (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    def process_frame(self, frame):
        """Enhanced frame processing with Kalman velocity extraction"""
        frame_start_time = time.time()
        self.frame_count += 1

        # Run YOLO detection
        results = self.model(frame, stream=True)

        # Process detections
        detections = []
        detection_data = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = box.conf[0].item()
                cls = int(box.cls[0])

                if (self.classNames[cls] in self.vehicle_classes and 
                    conf > self.conf_threshold):
                    width, height = x2 - x1, y2 - y1
                    if width > 30 and height > 30:
                        detection = np.array([x1, y1, x2, y2, conf])
                        detections.append(detection)
                        detection_data.append({
                            'bbox': [x1, y1, x2, y2],
                            'class': self.classNames[cls],
                            'confidence': conf,
                            'width': width,
                            'height': height
                        })

        # Auto-calibrate if not calibrated
        self.auto_calibrate(detection_data, frame)

        # Update tracking
        if len(detections) > 0:
            detections_array = np.array(detections)
        else:
            detections_array = np.empty((0, 5))

        tracked_objects = self.tracker.update(detections_array)

        # Draw detection line
        cv2.line(frame, 
                (self.lane_coordinates[0], self.lane_coordinates[1]),
                (self.lane_coordinates[2], self.lane_coordinates[3]), 
                (0, 0, 255), 5)

        # Process tracked objects with enhanced speed calculation
        current_hour = datetime.now().strftime("%H")
        current_time = datetime.now()

        for tracked_obj in tracked_objects:
            x1, y1, x2, y2, obj_id = map(int, tracked_obj[:5])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Update vehicle classification
            if obj_id not in self.vehicle_info:
                # Find closest detection for classification
                min_dist = float('inf')
                closest_class = "Unknown"
                for det in detection_data:
                    det_cx = (det['bbox'][0] + det['bbox'][2]) // 2
                    det_cy = (det['bbox'][1] + det['bbox'][3]) // 2
                    dist = np.sqrt((cx - det_cx)**2 + (cy - det_cy)**2)
                    if dist < min_dist:
                        min_dist = dist
                        closest_class = det['class']
                self.vehicle_info[obj_id] = closest_class

            # Extract Kalman velocity and calculate speed
            velocity = self.extract_kalman_velocity(obj_id)
            speed_kmh = self.calculate_speed_from_velocity(velocity)

            # Enhanced vehicle visualization
            self.draw_enhanced_vehicle(frame, x1, y1, x2, y2, obj_id, speed_kmh)

            # Check line crossing and record data
            if (self.lane_coordinates[0] < cx < self.lane_coordinates[2] and 
                abs(cy - self.lane_coordinates[1]) < 15):
                if obj_id not in self.total_count:
                    self.total_count.append(obj_id)
                    self.class_counts[self.vehicle_info[obj_id]] += 1
                    self.hourly_counts[current_hour][self.vehicle_info[obj_id]] += 1

                    # Record to CSV
                    self.data_exporter.add_record({
                        'timestamp': current_time.isoformat(),
                        'vehicle_id': obj_id,
                        'vehicle_class': self.vehicle_info[obj_id],
                        'speed_kmh': round(speed_kmh, 2),
                        'position_x': cx,
                        'position_y': cy,
                        'frame_number': self.frame_count,
                        'calibration_ppm': round(self.pixels_per_meter, 2) if self.is_calibrated else 0
                    })

        # Draw enhanced analytics
        self.draw_enhanced_analytics(frame)

        # Calculate processing time
        processing_time = time.time() - frame_start_time
        self.processing_times.append(processing_time)

        return frame

    def draw_enhanced_vehicle(self, frame, x1, y1, x2, y2, obj_id, speed_kmh):
        """Draw enhanced vehicle visualization with speed"""
        vehicle_class = self.vehicle_info.get(obj_id, "Unknown")

        # Color coding by vehicle type
        colors = {
            'car': (0, 255, 0),      # Green
            'truck': (0, 0, 255),    # Red  
            'bus': (255, 0, 0),      # Blue
            'motorbike': (255, 255, 0) # Cyan
        }
        color = colors.get(vehicle_class, (255, 255, 255))

        # Enhanced bounding box
        cvzone.cornerRect(frame, (x1, y1, x2 - x1, y2 - y1), 
                         l=12, rt=3, colorR=color)

        # Vehicle ID and class
        id_text = f"ID:{obj_id} {vehicle_class.upper()}"
        cvzone.putTextRect(frame, id_text, (x1, max(35, y1)), 
                          scale=0.8, thickness=2, colorR=color)

        # Speed display (prominent)
        speed_text = f"{int(speed_kmh)} km/h"
        speed_bg_color = (0, 255, 0) if speed_kmh <= 50 else (0, 165, 255) if speed_kmh <= 80 else (0, 0, 255)

        # Draw speed above the vehicle
        speed_y = max(20, y1 - 10)
        cvzone.putTextRect(frame, speed_text, (x1, speed_y), 
                          scale=1.2, thickness=3, colorR=speed_bg_color)

        # Calibration indicator for cars (used in calibration)
        if vehicle_class == 'car' and not self.is_calibrated:
            cv2.circle(frame, (x1 + 10, y1 + 10), 5, (0, 255, 255), -1)

    def save_final_analytics(self):
        """Save comprehensive analytics"""
        # Save CSV data
        csv_path = self.data_exporter.save_to_csv()

        # Save JSON analytics
        analytics_data = {
            'session_info': {
                'total_vehicles': len(self.total_count),
                'total_frames': self.frame_count,
                'total_runtime': time.time() - self.start_time,
                'calibrated': self.is_calibrated,
                'pixels_per_meter': self.pixels_per_meter
            },
            'vehicle_distribution': dict(self.class_counts),
            'hourly_counts': dict(self.hourly_counts),
            'performance_stats': {
                'avg_processing_time': sum(self.processing_times) / len(self.processing_times) if self.processing_times else 0,
                'avg_fps': len(self.processing_times) / sum(self.processing_times) if self.processing_times else 0
            }
        }

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = f'enhanced_traffic_analytics_{timestamp}.json'
        with open(json_path, 'w') as f:
            json.dump(analytics_data, f, indent=4)

        print(f"\n📊 Analytics saved:")
        print(f"   📈 CSV: {csv_path}")
        print(f"   📋 JSON: {json_path}")

    def run(self):
        """Enhanced main processing loop"""
        print("\n🚀 Starting Enhanced Vehicle Recognition...")
        print("Controls:")
        print("  'q' - Quit")
        print("  's' - Save current analytics")
        print("  'c' - Force calibration reset")

        try:
            while True:
                success, frame = self.cap.read()
                if not success:
                    print("📹 End of video stream")
                    break

                # Process frame
                processed_frame = self.process_frame(frame)

                # Save frame to video
                self.video_writer.write(processed_frame)

                # Display frame
                cv2.imshow("Enhanced Traffic Monitoring System", processed_frame)

                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n🛑 Stopping system...")
                    break
                elif key == ord('s'):
                    print("\n💾 Saving current analytics...")
                    self.save_final_analytics()
                elif key == ord('c'):
                    print("\n🔄 Resetting calibration...")
                    self.is_calibrated = False
                    self.pixels_per_meter = 30

        finally:
            # Cleanup and final save
            print("\n🏁 Session complete!")
            self.save_final_analytics()
            self.cap.release()
            self.video_writer.release()
            cv2.destroyAllWindows()

            # Print session summary
            print(f"\n📈 SESSION SUMMARY:")
            print(f"   🚗 Total vehicles detected: {len(self.total_count)}")
            print(f"   ⏱️  Total runtime: {time.time() - self.start_time:.1f} seconds")
            print(f"   🎯 Calibration: {'✅ Auto-calibrated' if self.is_calibrated else '❌ Default values used'}")
            if self.is_calibrated:
                print(f"   📏 Pixels per meter: {self.pixels_per_meter:.2f}")

# Usage example
if __name__ == "__main__":
    # You can modify these parameters
    monitor = TrafficMonitor(
        video_source="video3.mp4",  # Change to your video file or 0 for webcam
        model_path="yolo11n.pt",    # YOLO model
        class_file="coco.names"     # Class definitions
    )
    monitor.run()
