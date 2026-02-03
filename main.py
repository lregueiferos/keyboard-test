import cv2
import numpy as np
from ultralytics import YOLO
import time
import tkinter as tk
from tkinter import ttk
from threading import Thread
import json
import os
from collections import deque
import platform

# --- 1. FILTERS & GEOMETRY ---
class OneEuroFilter:
    def __init__(self, freq, mincutoff=1.0, beta=0.0, dcutoff=1.0):
        self.freq, self.mincutoff, self.beta, self.dcutoff = freq, mincutoff, beta, dcutoff
        self.x_prev, self.dx_prev = None, 0

    def filter(self, x):
        if x is None: return None
        if self.x_prev is None: self.x_prev = x; return x
        dx = (x - self.x_prev) * self.freq
        edx = self.dx_prev + (1.0/(1.0 + (1.0/(2*np.pi*self.dcutoff))/(1.0/self.freq))) * (dx - self.dx_prev)
        cutoff = self.mincutoff + self.beta * abs(edx)
        alpha = 1.0 / (1.0 + (1.0/(2*np.pi*cutoff))/(1.0/self.freq))
        out = self.x_prev + alpha * (x - self.x_prev)
        self.x_prev, self.dx_prev = out, edx
        return out

X_SP, Y_SP = 1.8, 1.9
KEY_MAP = {
    '1': [0.0, -Y_SP, 0], '2': [X_SP, -Y_SP, 0], '3': [X_SP*2, -Y_SP, 0], '4': [X_SP*3, -Y_SP, 0],
    '5': [X_SP*4, -Y_SP, 0], '6': [X_SP*5, -Y_SP, 0], '7': [X_SP*6, -Y_SP, 0], '8': [X_SP*7, -Y_SP, 0],
    '9': [X_SP*8, -Y_SP, 0], '0': [X_SP*9, -Y_SP, 0],
    'Q': [0.0, 0.0, 0], 'W': [X_SP, 0.0, 0], 'E': [X_SP*2, 0.0, 0], 'R': [X_SP*3, 0.0, 0],
    'T': [X_SP*4, 0.0, 0], 'Y': [X_SP*5, 0.0, 0], 'U': [X_SP*6, 0.0, 0], 'I': [X_SP*7, 0.0, 0],
    'O': [X_SP*8, 0.0, 0], 'P': [X_SP*9, 0.0, 0],
    'A': [0.45, Y_SP, 0], 'S': [0.45+X_SP, Y_SP, 0], 'D': [0.45+X_SP*2, Y_SP, 0], 'F': [0.45+X_SP*3, Y_SP, 0],
    'G': [0.45+X_SP*4, Y_SP, 0], 'H': [0.45+X_SP*5, Y_SP, 0], 'J': [0.45+X_SP*6, Y_SP, 0], 'K': [0.45+X_SP*7, Y_SP, 0], 'L': [0.45+X_SP*8, Y_SP, 0],
    'Z': [1.35, Y_SP*2, -4.0], 'X': [1.35+X_SP, Y_SP*2, 0], 'C': [1.35+X_SP*2, Y_SP*2, 0], 'V': [1.35+X_SP*3, Y_SP*2, 0],
    'B': [1.35+X_SP*4, Y_SP*2, 0], 'N': [1.35+X_SP*5, Y_SP*2, 0], 'M': [1.35+X_SP*6, Y_SP*2, 0],
    'Space': [X_SP*5.5, Y_SP*3, 0]
}

# --- 2. SHARED STATE & STATS ---
current_cam_pos = [0.0, 0.0, 50.0]
current_error = 0.0
focal_length = 950.0 
dist_coeffs = np.zeros((5, 1), dtype=np.float32)
target_sequence = ""
finger_len = 2.0
is_calibrating = False

# Statistics Buffers
pos_history = deque(maxlen=50) # Store last 50 readings for variance math
variances = [0.0, 0.0, 0.0]

# --- 3. UI WINDOW ---
def run_ui():
    global target_sequence, is_calibrating, focal_length, dist_coeffs, variances
    root = tk.Tk()
    root.title("Logitech Tracker Pro")
    root.geometry("450x600")
    nb = ttk.Notebook(root); nb.pack(expand=True, fill='both')

    t1 = ttk.Frame(nb); nb.add(t1, text='Translations')
    tk.Label(t1, text="Target Text:").pack()
    ent = tk.Entry(t1, font=("Arial", 12)); ent.pack()
    out_box = tk.Text(t1, height=18, width=50); out_box.pack()

    t2 = ttk.Frame(nb); nb.add(t2, text='Optimizer')
    err_txt = tk.Label(t2, text="Error: 0.0px", font=("Arial", 18), fg="blue"); err_txt.pack(pady=20)
    foc_txt = tk.Label(t2, text=f"Focal: {focal_length:.1f}"); foc_txt.pack()
    
    def toggle_calib():
        global is_calibrating
        is_calibrating = not is_calibrating
        btn_cal.config(text="STOP & LOCK" if is_calibrating else "START OPTIMIZING", 
                       bg="red" if is_calibrating else "green")
        if not is_calibrating: save_calib()

    btn_cal = tk.Button(t2, text="START OPTIMIZING", command=toggle_calib, bg="green", fg="white", font=("Arial", 12, "bold"))
    btn_cal.pack(pady=10)

    # --- VARIANCE TAB ---
    t3 = ttk.Frame(nb); nb.add(t3, text='Variance Monitor')
    tk.Label(t3, text="Measurement Stability (Std Dev)", font=("Arial", 12, "bold")).pack(pady=10)
    var_x_lbl = tk.Label(t3, text="X Variance: 0.00", font=("Courier", 14)); var_x_lbl.pack()
    var_y_lbl = tk.Label(t3, text="Y Variance: 0.00", font=("Courier", 14)); var_y_lbl.pack()
    var_z_lbl = tk.Label(t3, text="Z Variance: 0.00", font=("Courier", 14)); var_z_lbl.pack()
    
    tk.Label(t3, text="\nLow numbers = Stable Tracking\nHigh numbers = Jitter/Noise", justify="center", fg="gray").pack()

    def save_calib():
        data = {"focal": float(focal_length), "dist": dist_coeffs.flatten().tolist()}
        with open("cam_calib.json", "w") as f: json.dump(data, f)

    def load_calib():
        global focal_length, dist_coeffs
        if os.path.exists("cam_calib.json"):
            try:
                with open("cam_calib.json", "r") as f:
                    data = json.load(f)
                    focal_length = float(data["focal"])
                    dist_coeffs = np.array(data["dist"], dtype=np.float32).reshape(-1, 1)
            except: pass

    load_calib()

    def loop():
        global target_sequence
        target_sequence = ent.get().upper()
        out_box.delete(1.0, tk.END)
        res = f"X:{current_cam_pos[0]:.1f} Y:{current_cam_pos[1]:.1f} Z:{current_cam_pos[2]:.1f}\n" + "-"*40 + "\n"
        for c in target_sequence:
            k = 'Space' if c == ' ' else c
            if k in KEY_MAP:
                res += f"{c}: dX:{KEY_MAP[k][0]-current_cam_pos[0]:.1f} dY:{KEY_MAP[k][1]-current_cam_pos[1]:.1f} Z:{current_cam_pos[2]+KEY_MAP[k][2]-finger_len:.1f}\n"
        out_box.insert(tk.END, res)
        
        # Update Labels
        err_txt.config(text=f"Error: {current_error:.2f} px")
        foc_txt.config(text=f"Focal Length: {focal_length:.1f}")
        
        # Update Variance Labels
        var_x_lbl.config(text=f"X StdDev: {variances[0]:.4f}", fg="green" if variances[0] < 0.1 else "red")
        var_y_lbl.config(text=f"Y StdDev: {variances[1]:.4f}", fg="green" if variances[1] < 0.1 else "red")
        var_z_lbl.config(text=f"Z StdDev: {variances[2]:.4f}", fg="green" if variances[2] < 0.2 else "red")
        
        root.after(100, loop)
    loop(); root.mainloop()

Thread(target=run_ui, daemon=True).start()

# --- 4. ENGINE ---
model = YOLO("main-x.pt")
fx, fy, fz = OneEuroFilter(30, 0.01, 0.01), OneEuroFilter(30, 0.005, 0.0005), OneEuroFilter(30, 0.01, 0.01)

# Use platform-specific camera backend
if platform.system() == "Windows":
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
else:
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
W, H = 1280, 720
last_valid_raw = None



while True:
    ret, frame = cap.read()
    if not ret: break
    
    cam_matrix = np.array([[focal_length, 0, W/2], [0, focal_length, H/2], [0, 0, 1]], dtype=np.float32)

    results = model(frame, conf=0.45, verbose=False)
    candidates = []
    if results[0].boxes:
        for box in results[0].boxes:
            label = model.names[int(box.cls[0])]
            if label in KEY_MAP:
                xy = box.xyxy[0].cpu().numpy()
                candidates.append({'pixel': [(xy[0]+xy[2])/2, (xy[1]+xy[3])/2], 'ref': KEY_MAP[label]})

    if len(candidates) >= 18:
        img_pts = np.array([c['pixel'] for c in candidates], dtype=np.float32)
        obj_pts = np.array([c['ref'] for c in candidates], dtype=np.float32)

        if is_calibrating:
            try:
                _, K, dist_new, _, _ = cv2.calibrateCamera([obj_pts], [img_pts.reshape(-1,1,2)], (W, H), cam_matrix, dist_coeffs, 
                                                           flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_PRINCIPAL_POINT)
                new_f = (K[0, 0] + K[1, 1]) / 2
                if 700 < new_f < 1800:
                    focal_length = focal_length * 0.95 + new_f * 0.05
                    dist_coeffs = (dist_coeffs * 0.95 + dist_new.astype(np.float32) * 0.05)
            except: pass

        ret_pnp, rvec, tvec, _ = cv2.solvePnPRansac(obj_pts, img_pts, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_SQPNP)
        
        if ret_pnp:
            try:
                proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, cam_matrix, dist_coeffs)
                current_error = np.sqrt(np.mean(np.sum((img_pts - proj.reshape(-1, 2))**2, axis=1)))
                rmat, _ = cv2.Rodrigues(rvec)
                c_pos = -np.matrix(rmat).T * np.matrix(tvec)
                raw = np.array([float(c_pos[0].item()), float(c_pos[1].item()), abs(float(c_pos[2].item()))], dtype=np.float32)
                
                if last_valid_raw is None or np.linalg.norm(raw - last_valid_raw) < 20.0:
                    current_cam_pos = [fx.filter(raw[0]), fy.filter(raw[1]), fz.filter(raw[2])]
                    last_valid_raw = raw
                    
                    # VARIANCE MATH
                    pos_history.append(current_cam_pos)
                    if len(pos_history) > 2:
                        variances = np.std(pos_history, axis=0).tolist()
            except: pass

    for c in candidates: cv2.circle(frame, (int(c['pixel'][0]), int(c['pixel'][1])), 3, (0, 255, 0), -1)
    cv2.imshow("Logitech Pro 9000 Main", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release(); cv2.destroyAllWindows()