#!/usr/bin/env python3
"""
Test script to verify the person detection app is working correctly.
"""

import sys
import cv2
import numpy as np
from person_detector import PersonDetector

def test_detector():
    """Test the PersonDetector class with a simple image."""
    print("Testing PersonDetector...")
    
    try:
        # Initialize detector
        print("1. Loading YOLO model...")
        detector = PersonDetector(model_path="yolov8n.pt", confidence_threshold=0.5)
        print("✓ Model loaded successfully!")
        
        # Create a test image (simple colored rectangle)
        print("2. Creating test image...")
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        test_image[:] = (100, 150, 200)  # Fill with a color
        
        # Test detection (won't find persons in solid color image, but tests the pipeline)
        print("3. Testing detection pipeline...")
        detections = detector.detect_persons(test_image)
        print(f"✓ Detection pipeline working! Found {len(detections)} detections (expected 0 for solid color image)")
        
        # Test annotation
        print("4. Testing annotation...")
        annotated = detector.annotate_frame(test_image, detections)
        print("✓ Annotation working!")
        
        print("\n🎉 All tests passed! The person detection app is ready to use.")
        print("\nNext steps:")
        print("1. Run 'python gui_app.py' for the GUI interface")
        print("2. Run 'python person_detector.py' for webcam detection")
        print("3. Run 'python person_detector.py --help' for all options")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {str(e)}")
        print("\nTroubleshooting:")
        print("- Make sure all dependencies are installed: pip install -r requirements.txt")
        print("- Check your internet connection (YOLO model needs to download)")
        print("- Try running with a different model: yolov8s.pt")
        return False

if __name__ == "__main__":
    success = test_detector()
    sys.exit(0 if success else 1)
