import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import threading
from PIL import Image, ImageTk
import numpy as np
from person_detector import PersonDetector
import os


class PersonDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Person Detection App")
        self.root.geometry("1200x800")
        
        # Initialize detector
        self.detector = None
        self.is_processing = False
        self.cap = None
        self.current_frame = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Control panel
        control_frame = ttk.LabelFrame(main_frame, text="Controls", padding="10")
        control_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10))
        
        # Model selection
        ttk.Label(control_frame, text="Model:").grid(row=0, column=0, sticky=tk.W, padx=(0, 5))
        self.model_var = tk.StringVar(value="yolov8n.pt")
        model_combo = ttk.Combobox(control_frame, textvariable=self.model_var, 
                                  values=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        model_combo.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=(0, 10))
        
        # Confidence threshold
        ttk.Label(control_frame, text="Confidence:").grid(row=0, column=2, sticky=tk.W, padx=(0, 5))
        self.confidence_var = tk.DoubleVar(value=0.5)
        confidence_scale = ttk.Scale(control_frame, from_=0.1, to=1.0, 
                                   variable=self.confidence_var, orient=tk.HORIZONTAL)
        confidence_scale.grid(row=0, column=3, sticky=(tk.W, tk.E), padx=(0, 10))
        
        self.confidence_label = ttk.Label(control_frame, text="0.50")
        self.confidence_label.grid(row=0, column=4, sticky=tk.W)
        confidence_scale.configure(command=self.update_confidence_label)
        
        # Buttons
        button_frame = ttk.Frame(control_frame)
        button_frame.grid(row=1, column=0, columnspan=5, pady=(10, 0))
        
        self.load_model_btn = ttk.Button(button_frame, text="Load Model", command=self.load_model)
        self.load_model_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.webcam_btn = ttk.Button(button_frame, text="Start Webcam", command=self.toggle_webcam)
        self.webcam_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.load_video_btn = ttk.Button(button_frame, text="Load Video", command=self.load_video)
        self.load_video_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        self.save_frame_btn = ttk.Button(button_frame, text="Save Frame", command=self.save_frame)
        self.save_frame_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        # Video display
        video_frame = ttk.LabelFrame(main_frame, text="Video Feed", padding="10")
        video_frame.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        self.video_label = ttk.Label(video_frame, text="No video loaded", anchor=tk.CENTER)
        self.video_label.pack(expand=True, fill=tk.BOTH)
        
        # Statistics panel
        stats_frame = ttk.LabelFrame(main_frame, text="Statistics", padding="10")
        stats_frame.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        self.stats_text = tk.Text(stats_frame, width=30, height=20, state=tk.DISABLED)
        scrollbar = ttk.Scrollbar(stats_frame, orient=tk.VERTICAL, command=self.stats_text.yview)
        self.stats_text.configure(yscrollcommand=scrollbar.set)
        
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(main_frame, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(10, 0))
        
        # Initialize stats
        self.frame_count = 0
        self.total_persons = 0
        self.update_stats()
        
    def update_confidence_label(self, value):
        self.confidence_label.config(text=f"{float(value):.2f}")
        
    def load_model(self):
        try:
            self.status_var.set("Loading model...")
            self.root.update()
            
            model_path = self.model_var.get()
            confidence = self.confidence_var.get()
            
            self.detector = PersonDetector(model_path=model_path, confidence_threshold=confidence)
            self.status_var.set(f"Model loaded: {model_path}")
            
            # Enable buttons
            self.webcam_btn.config(state=tk.NORMAL)
            self.load_video_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            self.status_var.set("Error loading model")
    
    def toggle_webcam(self):
        if not self.detector:
            messagebox.showwarning("Warning", "Please load a model first")
            return
            
        if not self.is_processing:
            self.start_webcam()
        else:
            self.stop_processing()
    
    def start_webcam(self):
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open webcam")
                return
                
            self.is_processing = True
            self.webcam_btn.config(text="Stop Webcam")
            self.status_var.set("Processing webcam...")
            
            # Reset stats
            self.frame_count = 0
            self.total_persons = 0
            
            # Start processing thread
            self.processing_thread = threading.Thread(target=self.process_webcam)
            self.processing_thread.daemon = True
            self.processing_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start webcam: {str(e)}")
            self.is_processing = False
    
    def load_video(self):
        if not self.detector:
            messagebox.showwarning("Warning", "Please load a model first")
            return
            
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                self.cap = cv2.VideoCapture(file_path)
                if not self.cap.isOpened():
                    messagebox.showerror("Error", "Could not open video file")
                    return
                    
                self.is_processing = True
                self.webcam_btn.config(text="Stop Video")
                self.status_var.set(f"Processing video: {os.path.basename(file_path)}")
                
                # Reset stats
                self.frame_count = 0
                self.total_persons = 0
                
                # Start processing thread
                self.processing_thread = threading.Thread(target=self.process_video)
                self.processing_thread.daemon = True
                self.processing_thread.start()
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load video: {str(e)}")
    
    def process_webcam(self):
        while self.is_processing and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
                
            self.process_frame(frame)
    
    def process_video(self):
        while self.is_processing and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                self.stop_processing()
                break
                
            self.process_frame(frame)
            
            # Add small delay for video playback
            cv2.waitKey(30)
    
    def process_frame(self, frame):
        try:
            # Detect persons
            detections = self.detector.detect_persons(frame)
            person_count = len(detections)
            
            # Annotate frame
            annotated_frame = self.detector.annotate_frame(frame, detections)
            
            # Update stats
            self.frame_count += 1
            self.total_persons += person_count
            
            # Store current frame
            self.current_frame = annotated_frame.copy()
            
            # Convert frame for display
            rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            
            # Resize frame to fit display
            height, width = rgb_frame.shape[:2]
            max_width, max_height = 640, 480
            
            if width > max_width or height > max_height:
                scale = min(max_width/width, max_height/height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                rgb_frame = cv2.resize(rgb_frame, (new_width, new_height))
            
            # Convert to PIL Image and then to PhotoImage
            pil_image = Image.fromarray(rgb_frame)
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update display in main thread
            self.root.after(0, self.update_display, photo, person_count)
            
        except Exception as e:
            print(f"Error processing frame: {e}")
    
    def update_display(self, photo, person_count):
        self.video_label.config(image=photo, text="")
        self.video_label.image = photo  # Keep a reference
        
        # Update stats
        self.update_stats(person_count)
    
    def update_stats(self, current_persons=0):
        self.stats_text.config(state=tk.NORMAL)
        self.stats_text.delete(1.0, tk.END)
        
        stats_info = f"""Frame Statistics:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Current Frame: {self.frame_count}
Persons in Frame: {current_persons}
Total Persons Detected: {self.total_persons}

Average per Frame: {self.total_persons/max(1, self.frame_count):.2f}

Model Information:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Model: {self.model_var.get()}
Confidence Threshold: {self.confidence_var.get():.2f}

Detection Classes:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✓ Person (COCO class 0)

Controls:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• Load Model: Initialize YOLO
• Start Webcam: Live detection
• Load Video: Process video file
• Save Frame: Export current frame
"""
        
        self.stats_text.insert(1.0, stats_info)
        self.stats_text.config(state=tk.DISABLED)
    
    def save_frame(self):
        if self.current_frame is not None:
            file_path = filedialog.asksaveasfilename(
                title="Save Frame",
                defaultextension=".jpg",
                filetypes=[("JPEG files", "*.jpg"), ("PNG files", "*.png"), ("All files", "*.*")]
            )
            
            if file_path:
                cv2.imwrite(file_path, self.current_frame)
                messagebox.showinfo("Success", f"Frame saved to {file_path}")
        else:
            messagebox.showwarning("Warning", "No frame to save")
    
    def stop_processing(self):
        self.is_processing = False
        
        if self.cap:
            self.cap.release()
            self.cap = None
            
        self.webcam_btn.config(text="Start Webcam")
        self.status_var.set("Stopped")
    
    def on_closing(self):
        self.stop_processing()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = PersonDetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
