#!/usr/bin/env python3
"""
Test script to verify YOLOv11 compatibility without camera access.
"""

import numpy as np
from person_detector import PersonDetector

def test_yolo11():
    """Test YOLOv11 model loading and inference."""
    print("Testing YOLOv11 compatibility...")
    
    try:
        # Test YOLOv11 model loading
        print("1. Loading YOLOv11 model...")
        detector = PersonDetector(model_path="yolo11n.pt", confidence_threshold=0.5)
        print("✓ YOLOv11 model loaded successfully!")
        
        # Create a test image
        print("2. Creating test image...")
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test detection pipeline
        print("3. Testing YOLOv11 inference...")
        detections = detector.detect_persons(test_image)
        print(f"✓ YOLOv11 inference working! Found {len(detections)} detections")
        
        # Test annotation
        print("4. Testing annotation with YOLOv11...")
        annotated = detector.annotate_frame(test_image, detections)
        print("✓ Annotation working with YOLOv11!")
        
        print("\n🎉 YOLOv11 is now fully compatible!")
        print("\nThe camera permission issue is separate from YOLOv11 compatibility.")
        print("To fix camera access:")
        print("1. Go to System Preferences > Security & Privacy > Camera")
        print("2. Allow Terminal/Python to access the camera")
        print("3. Or test with a video file instead of webcam")
        
        return True
        
    except Exception as e:
        print(f"❌ YOLOv11 test failed: {str(e)}")
        return False

if __name__ == "__main__":
    test_yolo11()
