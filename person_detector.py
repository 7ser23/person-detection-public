import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv
from typing import Optional
import argparse


class PersonDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the person detector with YOLO model.
        
        Args:
            model_path: Path to YOLO model (will download if not exists)
            confidence_threshold: Minimum confidence for detections
        """
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        
        # Initialize supervision components
        self.box_annotator = sv.BoxAnnotator(thickness=2, text_thickness=1, text_scale=0.5)
        self.label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)
        
    def detect_persons(self, frame: np.ndarray) -> sv.Detections:
        """
        Detect persons in a frame using YOLO.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            Supervision Detections object containing person detections
        """
        # Run YOLO inference
        results = self.model(frame, verbose=False)[0]
        
        # Convert to supervision format
        detections = sv.Detections.from_ultralytics(results)
        
        # Filter for person class (class_id = 0 in COCO dataset)
        person_detections = detections[detections.class_id == 0]
        
        # Filter by confidence threshold
        person_detections = person_detections[person_detections.confidence >= self.confidence_threshold]
        
        return person_detections
    
    def annotate_frame(self, frame: np.ndarray, detections: sv.Detections) -> np.ndarray:
        """
        Annotate frame with detection boxes and labels.
        
        Args:
            frame: Input frame
            detections: Person detections
            
        Returns:
            Annotated frame
        """
        # Create labels
        labels = [
            f"Person {confidence:.2f}"
            for confidence in detections.confidence
        ]
        
        # Annotate frame
        annotated_frame = self.box_annotator.annotate(
            scene=frame.copy(), detections=detections
        )
        annotated_frame = self.label_annotator.annotate(
            scene=annotated_frame, detections=detections, labels=labels
        )
        
        return annotated_frame
    
    def process_video(self, source: str, output_path: Optional[str] = None, display: bool = True):
        """
        Process video for person detection.
        
        Args:
            source: Video source (file path, webcam index, or URL)
            output_path: Optional path to save output video
            display: Whether to display video in real-time
        """
        # Open video source
        if isinstance(source, int) or source.isdigit():
            cap = cv2.VideoCapture(int(source))
        else:
            cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {source}")
        
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path is provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_count = 0
        total_persons = 0
        
        print(f"Processing video: {source}")
        print(f"Resolution: {width}x{height} @ {fps} FPS")
        print("Press 'q' to quit, 's' to save current frame")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detect persons
                detections = self.detect_persons(frame)
                person_count = len(detections)
                total_persons += person_count
                
                # Annotate frame
                annotated_frame = self.annotate_frame(frame, detections)
                
                # Add frame info
                info_text = f"Frame: {frame_count} | Persons: {person_count} | Total: {total_persons}"
                cv2.putText(annotated_frame, info_text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # Write frame if output is specified
                if writer:
                    writer.write(annotated_frame)
                
                # Display frame
                if display:
                    cv2.imshow('Person Detection', annotated_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        save_path = f"frame_{frame_count}.jpg"
                        cv2.imwrite(save_path, annotated_frame)
                        print(f"Saved frame to {save_path}")
                
                # Print progress every 100 frames
                if frame_count % 100 == 0:
                    print(f"Processed {frame_count} frames, detected {total_persons} persons total")
        
        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            if display:
                cv2.destroyAllWindows()
            
            print(f"\nProcessing complete!")
            print(f"Total frames processed: {frame_count}")
            print(f"Total persons detected: {total_persons}")
            print(f"Average persons per frame: {total_persons/frame_count:.2f}")


def main():
    parser = argparse.ArgumentParser(description="Person Detection using YOLO")
    parser.add_argument("--source", "-s", default="0", 
                       help="Video source (file path, webcam index, or URL)")
    parser.add_argument("--output", "-o", default=None,
                       help="Output video path (optional)")
    parser.add_argument("--model", "-m", default="yolov8n.pt",
                       help="YOLO model path")
    parser.add_argument("--confidence", "-c", type=float, default=0.5,
                       help="Confidence threshold for detections")
    parser.add_argument("--no-display", action="store_true",
                       help="Don't display video in real-time")
    
    args = parser.parse_args()
    
    # Initialize detector
    detector = PersonDetector(
        model_path=args.model,
        confidence_threshold=args.confidence
    )
    
    # Process video
    detector.process_video(
        source=args.source,
        output_path=args.output,
        display=not args.no_display
    )


if __name__ == "__main__":
    main()
