import win32api
import win32con
import numpy as np
import threading
import time 
import cv2
import mss
import os
import sys
import warnings

# Suppress all warnings
warnings.filterwarnings('ignore')

import onnxruntime as ort

class Config:
    def __init__(self):
        self.width = 1920
        self.height = 1080
        
        self.center_x = self.width // 2
        self.center_y = self.height // 2
        
        self.capture_width = 320
        self.capture_height = 320
        self.capture_left = self.center_x - self.capture_width // 2
        self.capture_top = self.center_y - self.capture_height // 2
        self.crosshairX = self.capture_width // 2
        self.crosshairY = self.capture_height // 2
        
        self.region = {
            "top": self.capture_top,
            "left": self.capture_left,
            "width": self.capture_width,
            "height": self.capture_height
        }

        self.Running = True
        self.AimToggle = True
        self.InstaStep = False
        self.Sensitivity = 1
        self.MovementCoefficientX = 0.80
        self.MovementCoefficientY = 0.65
        self.movementSteps = 5
        self.delay = 0.007
        self.radius = 100
        
        # Statistics
        self.targets_detected = 0
        self.targets_locked = 0
        self.fps = 0
        self.last_time = time.time()
        self.frame_count = 0

config = Config()

class SimpleTerminalUI:
    def __init__(self):
        self.input_thread = None
        
    def print_header(self):
        """Print the main header"""
        print("""
  ██████╗ ███████╗██████╗ ██╗    ██╗ ██████╗ ██╗     ███████╗    ██╗     ██╗████████╗███████╗
██╔══██╗██╔════╝██╔══██╗██║    ██║██╔═══██╗██║     ██╔════╝    ██║     ██║╚══██╔══╝██╔════╝
██████╔╝█████╗  ██║  ██║██║ █╗ ██║██║   ██║██║     █████╗      ██║     ██║   ██║   █████╗  
██╔══██╗██╔══╝  ██║  ██║██║███╗██║██║   ██║██║     ██╔══╝      ██║     ██║   ██║   ██╔══╝  
██║  ██║███████╗██████╔╝╚███╔███╔╝╚██████╔╝███████╗██║         ███████╗██║   ██║   ███████╗
╚═╝  ╚═╝╚══════╝╚═════╝  ╚══╝╚══╝  ╚═════╝ ╚══════╝╚═╝         ╚══════╝╚═╝   ╚═╝   ╚══════╝
                                                                                           
        """)
        print("="*60)
        print("ONNX GPU TERMINAL INTERFACE")
        print("="*60 + "\n")
    
    def print_status(self):
        """Print real-time status information"""
        # Update FPS
        current_time = time.time()
        if current_time - config.last_time >= 1.0:
            config.fps = config.frame_count
            config.frame_count = 0
            config.last_time = current_time
        else:
            config.frame_count += 1
        
        print("\n--- STATUS ---")
        print(f"Aim:       {'[ON]' if config.AimToggle else '[OFF]'}")
        print(f"FPS:       {config.fps:.1f}")
        print(f"Targets:   {config.targets_detected} detected")
    
    def print_settings(self):
        """Print current settings"""
        print("\n--- SETTINGS ---")
        print(f"Sensitivity:     {config.Sensitivity:.2f} (Range: 1-10)")
        print(f"Delay:           {config.delay:.3f}s")
        print(f"Coeff X:         {config.MovementCoefficientX:.2f}")
        print(f"Coeff Y:         {config.MovementCoefficientY:.2f}")
        print(f"FOV Radius:      {config.radius}")
    
    def print_commands(self):
        """Print available commands"""
        print("\n--- COMMANDS ---")
        print("true         - Turn aim ON")
        print("false        - Turn aim OFF")
        print("sensitivity  - Change sensitivity (1-10)")
        print("quit         - Exit program\n")
    
    def input_handler(self):
        """Handle user input in a separate thread"""
        while config.Running:
            try:
                user_input = input("> ").strip().lower()
                
                if user_input == "true":
                    config.AimToggle = True
                    print("✓ Aim toggled ON")
                
                elif user_input == "false":
                    config.AimToggle = False
                    print("✓ Aim toggled OFF")
                
                elif user_input == "sensitivity":
                    try:
                        value = float(input("Enter sensitivity (1-10): "))
                        if 1 <= value <= 10:
                            config.Sensitivity = value
                            print(f"✓ Sensitivity set to {value}")
                        else:
                            print("✗ Please enter a value between 1 and 10")
                    except ValueError:
                        print("✗ Invalid input. Please enter a number.")
                
                elif user_input == "quit":
                    config.Running = False
                    print("✓ Quitting AimAssist...")
                    break
                
                else:
                    if user_input:  # Only print if not empty input
                        print("✗ Unknown command. Type: true, false, sensitivity, or quit")
            
            except KeyboardInterrupt:
                config.Running = False
                print("\n✓ Quitting AimAssist...")
                break
            except EOFError:
                break

def preprocess_frame(frame, target_size=640):
    """Preprocess frame for ONNX YOLOv8 - GPU optimized"""
    img = cv2.resize(frame, (target_size, target_size))
    img = img[:, :, ::-1].transpose(2, 0, 1)
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    return img

def postprocess_onnx(outputs, original_width, original_height, conf_threshold=0.5):
    """Postprocess ONNX YOLOv8 output - optimized with NumPy vectorization"""
    predictions = outputs[0][0].T
    
    scores = predictions[:, 4:]
    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)
    
    mask = (confidences > conf_threshold) & (class_ids == 0)
    filtered_preds = predictions[mask]
    
    if len(filtered_preds) == 0:
        return np.array([])
    
    scale_w = original_width / 640
    scale_h = original_height / 640
    
    x_centers = filtered_preds[:, 0] * scale_w
    y_centers = filtered_preds[:, 1] * scale_h
    widths = filtered_preds[:, 2] * scale_w
    heights = filtered_preds[:, 3] * scale_h
    
    x1 = (x_centers - widths / 2).astype(np.int32)
    y1 = (y_centers - heights / 2).astype(np.int32)
    x2 = (x_centers + widths / 2).astype(np.int32)
    y2 = (y_centers + heights / 2).astype(np.int32)
    
    boxes = np.stack([x1, y1, x2, y2], axis=1)
    return boxes

def find_onnx_model():
    """Auto-detect .onnx files in current directory"""
    onnx_files = [f for f in os.listdir('.') if f.lower().endswith('.onnx')]
    
    if len(onnx_files) == 0:
        return None
    
    if 'dahood.onnx' in onnx_files:
        return 'dahood.onnx'
    elif 'best.onnx' in onnx_files:
        return 'best.onnx'
    else:
        return onnx_files[0]

def main():
    print("=" * 60)
    print("AimAssist - ONNX Auto-Detect")
    print("=" * 60)
    
    print("\n[1/3] Searching for .onnx models...")
    model_path = find_onnx_model()
    
    if model_path is None:
        print("✗ No .onnx files found in current directory!")
        print("\nPlace one of these files here:")
        print("  - dahood.onnx")
        print("  - best.onnx")
        print("  - any_model.onnx")
        return
    
    print(f"✓ Found: {model_path}")
    
    print("\n[2/3] Loading ONNX model on GPU...")
    
    available = ort.get_available_providers()
    print(f"Available providers: {available}")
    
    if 'CUDAExecutionProvider' in available:
        providers = ['CUDAExecutionProvider']
        gpu_type = "CUDA"
    elif 'DmlExecutionProvider' in available:
        providers = ['DmlExecutionProvider']
        gpu_type = "DirectML"
    else:
        print("\n✗ No GPU available - only CPU found")
        print("Install: pip install onnxruntime-directml")
        return
    
    try:
        session = ort.InferenceSession(model_path, providers=providers)
        print(f"✓ GPU ({gpu_type}) loaded successfully! 🚀")
    except Exception as e:
        print(f"✗ GPU loading error: {e}")
        return
    
    print("\n[3/3] Starting AimAssist...")
    screenCapture = mss.mss()
    
    # Create UI and start input thread
    ui = SimpleTerminalUI()
    ui.print_header()
    ui.print_settings()
    ui.print_commands()
    
    input_thread = threading.Thread(target=ui.input_handler, daemon=False)
    input_thread.start()
    
    print("✓ AimAssist running! Enter commands to control.\n")
    
    try:
        while config.Running:
            time.sleep(0.001)

            if config.AimToggle == False:
                time.sleep(0.1)
                continue
            
            try:
                GameFrame = np.array(screenCapture.grab(config.region))
                GameFrame = cv2.cvtColor(GameFrame, cv2.COLOR_BGRA2BGR)
                
                input_tensor = preprocess_frame(GameFrame)
                outputs = session.run(None, {session.get_inputs()[0].name: input_tensor})
                boxes = postprocess_onnx(outputs, config.capture_width, config.capture_height)
                
                config.targets_detected = len(boxes)
                
                if len(boxes) == 0:
                    continue
                
                x_centers = ((boxes[:, 0] + boxes[:, 2]) / 2).astype(np.int32)
                y_centers = ((boxes[:, 1] + boxes[:, 3]) / 2 * 0.085 + boxes[:, 1]).astype(np.int32)
                
                dx = x_centers - config.crosshairX
                dy = y_centers - config.crosshairY
                distances = np.sqrt(dx**2 + dy**2)
                
                indexMin = np.argmin(distances)
                min_distance = distances[indexMin]
                
                x1, y1, x2, y2 = boxes[indexMin]
                moveX = int(((x2 - x1) // 2 + x1 - config.crosshairX) // config.Sensitivity)
                moveY = int((y1 + (y2 - y1) * 0.085 - config.crosshairY) // config.Sensitivity)
                
                if min_distance < config.radius:
                    config.targets_locked += 1
                    for i in range(config.movementSteps):
                        win32api.mouse_event(
                            win32con.MOUSEEVENTF_MOVE,
                            int(moveX * config.MovementCoefficientX),
                            int(moveY * config.MovementCoefficientY),
                            0, 0
                        )
                        time.sleep(config.delay)
                    config.targets_locked = max(0, config.targets_locked - 1)
                    
            except Exception as e:
                time.sleep(0.1)
                continue
    
    except KeyboardInterrupt:
        config.Running = False
        print("\n✓ Quitting AimAssist...")
    
    input_thread.join(timeout=2)

if __name__ == "__main__":
    main()