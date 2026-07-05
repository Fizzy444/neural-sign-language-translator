import cv2
import os
import time
import tkinter as tk
from tkinter import simpledialog

def collect_data():
    # Hide the main tkinter window
    root = tk.Tk()
    root.withdraw()
    
    # Open a dialog to ask for the letter
    letter = simpledialog.askstring("Input", "Which letter do you want to collect data for?", parent=root)
    if not letter:
        print("No letter provided. Exiting...")
        return
        
    letter = letter.strip().upper()
    
    # Create the directory for the specific letter
    save_dir = os.path.join("data", "camera_dataset", letter)
    os.makedirs(save_dir, exist_ok=True)
    
    # Find existing files to determine starting index
    existing_files = os.listdir(save_dir)
    start_index = 0
    for f in existing_files:
        if f.startswith(f"{letter}_") and f.endswith(".jpg"):
            try:
                idx = int(f.split('_')[-1].split('.')[0])
                if idx > start_index:
                    start_index = idx
            except ValueError:
                pass
                
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
        
    # Attempt to set high framerate (will depend on what your webcam supports)
    cap.set(cv2.CAP_PROP_FPS, 60)
    
    print(f"Collecting 500 images for letter '{letter}'...")
    print("Starting in 3 seconds. Get ready!")
    for i in range(3, 0, -1):
        print(i)
        time.sleep(1)
        
    count = 0
    target_count = 500
    start_time = time.time()
    
    while count < target_count:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame.")
            break
            
        # Flip the frame horizontally (mirror effect)
        frame = cv2.flip(frame, 1)
            
        # Display the frame to the user with progress
        display_frame = frame.copy()
        cv2.putText(display_frame, f"Letter: {letter} | Count: {count}/{target_count}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Data Collection", display_frame)
        
        # Save the actual frame
        # Format: <letter>_<padded_number>.jpg
        img_name = os.path.join(save_dir, f"{letter}_{start_index + count + 1:04d}.jpg")
        cv2.imwrite(img_name, frame)
        
        count += 1
        
        # Wait a tiny bit and check for 'q' to quit early
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    end_time = time.time()
    print(f"Collection finished! Saved {count} images in {end_time - start_time:.2f} seconds.")
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    collect_data()
