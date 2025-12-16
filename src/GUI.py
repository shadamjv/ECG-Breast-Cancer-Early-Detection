import os
import threading
import queue
import time
from collections import deque
import numpy as np
import pandas as pd
from scipy.signal import welch
import joblib
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, font as tkfont
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import serial
import wfdb
from pyshimmer import ShimmerBluetooth, DataPacket, DEFAULT_BAUDRATE, EChannelType
import traceback
from pan_tompkins_plus_plus_v2 import Pan_Tompkins_Plus_Plus
ptpp = Pan_Tompkins_Plus_Plus()

# ==================== CONFIGURATION ====================
# Sampling & Display
DEFAULT_FS = 128
PLOT_UPDATE_MS = 150 
WIN_SEC = 30
MAX_SAMPLES = int(DEFAULT_FS * 3000)

# Queue & Threading
QUEUE_SIZE = 1000 
PROCESSING_INTERVAL = 1.0

# Acquisition
ACQUISITION_DURATION = 300  

# Shimmer Hardware
ECG_GAIN = 6.0
SHIMMER_VREF = 2.42
SHIMMER_ADC_BITS = 23

# Plotting
MAX_PLOT_POINTS = 2000
ECG_VOLTAGE_THRESHOLD = 10.0

def detect_r_peaks(ecg, fs):
    r_peaks = np.asarray(ptpp.rpeak_detection(ecg, fs), dtype=int)
    
    if len(r_peaks) == 0:
        return np.array([]), ecg - np.mean(ecg)
    
    # Koreksi Peak
    new_thresh = int(0.2 * fs)
    corrected_peaks = []
    flag = 0
    for i in range(len(r_peaks)):
        if i > 0:
            if (r_peaks[i] - r_peaks[i-1]) < new_thresh:
                if flag == 0:
                    flag = 1
                    continue
        corrected_peaks.append(r_peaks[i])
        flag = 0
    corrected_peaks = np.array(corrected_peaks)
    
    # Refined peak detection with local maximum
    window = int(0.05 * fs)
    refined_r_peaks = []
    
    for r in corrected_peaks:
        start = max(0, int(r - window))
        end = min(len(ecg), int(r + window))
        local_max = np.argmax(ecg[start:end]) + start
        refined_r_peaks.append(local_max)
    
    refined_r_peaks = np.array(refined_r_peaks)
    filtered = ecg - np.mean(ecg)
    
    return refined_r_peaks, filtered

def rr_from_peaks(peaks_idx, fs):
    times = peaks_idx / fs
    rr = np.diff(times)
    return rr, times

def compute_lf_hf_from_rr(rr_intervals, resample_fs=4.0):
    rr_intervals = np.array(rr_intervals, dtype=float)
    rr_intervals = rr_intervals[np.isfinite(rr_intervals) & (rr_intervals > 0)]
    
    if len(rr_intervals) < 5:
        return 0.0, 0.0
    
    rr_ms = rr_intervals * 1000.0
    t_rr = np.cumsum(np.concatenate(([0.0], rr_ms)))[:-1]
    tach = rr_ms - np.mean(rr_ms)
    
    t_uniform = np.arange(t_rr[0], t_rr[-1], 1000.0 / resample_fs)
    if len(t_uniform) < 4:
        return 0.0, 0.0
    
    interp = np.interp(t_uniform, t_rr, tach)
    f, pxx = welch(interp, fs=resample_fs, nperseg=min(256, len(interp)))
    
    lf_idx = (f >= 0.04) & (f < 0.15)
    hf_idx = (f >= 0.15) & (f <= 0.4)
    
    lf = np.trapezoid(pxx[lf_idx], f[lf_idx]) if np.any(lf_idx) else 0.0
    hf = np.trapezoid(pxx[hf_idx], f[hf_idx]) if np.any(hf_idx) else 0.0
    
    return lf, hf

class ECGApp:
    def __init__(self, master):
        self._shimmer = None
        self.master = master
        master.title("Breast Cancer Early Detection System")
        master.geometry("1240x760")
        self.start_display_time = time.time()
        
        self.style_setup()
        
        # Font setup
        self.font_regular = self._get_font("Montserrat", 11)
        self.font_bold = self._get_font("Montserrat", 13, weight="bold")
        self.font_header = self._get_font("Montserrat", 18, weight="bold")
        
        # State variables
        self.running = False
        self.ecg_queue = queue.Queue(maxsize=QUEUE_SIZE)
        self.buffer = deque(maxlen=MAX_SAMPLES)
        self.sampling_rate = DEFAULT_FS
        self.rr_intervals = np.array([])
        self.serial_port = None
        self._stop_event = threading.Event()
        
        # Model
        self.model = None
        self.best_threshold = 0.5
        self.flip_flag = False
        self._try_load_defaults()
        
        # Cache for plot data to avoid redundant calculations
        self._last_plot_len = 0
        self._cached_peaks = np.array([])
        self._cached_rr = np.array([])

        # Background processing thread
        self._processing_thread = None
        self._processing_lock = threading.Lock()
        self._last_processed_time = 0
        self.PROCESSING_INTERVAL = PROCESSING_INTERVAL 

        # Plot data cache (thread-safe)
        self._plot_data = {
            'win': np.array([]),
            't': np.array([]),
            'seg': np.array([]),
            'tseg': np.array([]),
            'filtered': np.array([]),
            'peaks': np.array([]),
            'ready': False
        }
        
        # Build UI
        self._build_ui()
        
        # Schedule plotting updates
        self._plot_after_id = None
        self._schedule_plot()
    
    def style_setup(self):
        self.bg_main = "#F8F9FB"
        self.btn_blue = "#A7C7E7"
        self.btn_green = "#C5F7C0"
        self.btn_red = "#F7C0C0"
        self.btn_yellow = "#F7E9C0"
        self.border = "#D1D5DB"
        
        s = ttk.Style()
        s.theme_use('default')
        s.configure("TLabel", background=self.bg_main, foreground="#333")
        s.configure("TFrame", background=self.bg_main)
        s.configure("TButton", background=self.btn_blue, foreground="#111")
        s.configure("Header.TLabel", font=("Helvetica", 14, "bold"))

    def clear_display(self):
        if self.running:
            self.stop()
            time.sleep(0.3)  
        
        self.buffer.clear()
        self.rr_intervals = np.array([])

        # Clear queue
        with self.ecg_queue.mutex:
            self.ecg_queue.queue.clear()
        
        # Reset cache
        with self._processing_lock:
            self._plot_data = {
                'win': np.array([]),
                't': np.array([]),
                'seg': np.array([]),
                'tseg': np.array([]),
                'filtered': np.array([]),
                'peaks': np.array([]),
                'ready': False
            }

        # Reset plots
        self.ax_ecg.cla()
        self.ax_psd.cla()
        self._draw_empty_plots()

        # Remove PSD drawn flag
        if hasattr(self, "_psd_drawn"):
            delattr(self, "_psd_drawn")

        # Reset value boxes
        self.class_value.config(text="-")
        self.confidence_value.config(text="-")
        self.rpeaks_box.config(text="-")
        self.time_box.config(text="-")

        # Reset info labels
        self.lf_label.config(text="LF: -")
        self.hf_label.config(text="HF: -")
        self.ratio_label.config(text="LF/HF: -")

        self.status_label.config(text="Status: Cleared")
        self.status_var.set("Display cleared - Ready for new session")

        # Reset timing
        self.start_display_time = time.time()
        self._last_processed_time = 0
        self._last_plot_len = 0

        # Redraw
        self.canvas.draw()
        messagebox.showinfo("Cleared", "All data and display have been reset.")

    def save_data(self):
        """Simpan hasil akuisisi ECG beserta analisis HRV dengan error handling"""
        try:
            if len(self.buffer) == 0:
                messagebox.showwarning("No data", "Belum ada data untuk disimpan.")
                return

            session_name = self.session_name_var.get().strip()
            if not session_name:
                messagebox.showwarning("Missing name", "Isi nama sesi sebelum menyimpan data.")
                return

            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp}_{session_name}.csv"

            fn = filedialog.asksaveasfilename(
                defaultextension=".csv",
                initialfile=filename,
                filetypes=[("CSV Files", "*.csv")],
                title="Save ECG Data"
            )
            if not fn:
                return

            data = np.array(self.buffer, dtype=float)
            t = np.arange(len(data)) / self.sampling_rate

            try:
                fs_int = int(self.sampling_rate)
                peaks, _ = detect_r_peaks(data, fs_int)
                
                if len(peaks) > 1:
                    rr, _ = rr_from_peaks(peaks, self.sampling_rate)
                else:
                    rr = np.array([])
                    messagebox.showwarning("Warning", "Tidak ada R-peaks terdeteksi.")
            except Exception as e:
                print(f"Error detecting peaks: {e}")
                peaks = np.array([])
                rr = np.array([])
                messagebox.showwarning("Warning", f"Error deteksi R-peaks: {str(e)}")

            # Hitung fitur
            start_compute = time.time()
            if len(rr) > 2:
                try:
                    lf, hf = compute_lf_hf_from_rr(rr)
                except Exception as e:
                    print(f"Error computing LF/HF: {e}")
                    lf, hf = 0.0, 0.0
            else:
                lf, hf = 0.0, 0.0
            
            computation_time = time.time() - start_compute
            ratio = lf / hf if hf > 0 else 0.0
            duration = len(data) / self.sampling_rate
            
            # Format timestamp dengan benar
            timestamp_start = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.start_timestamp))

            # Buat DataFrame
            df = pd.DataFrame({
                "time_sec": t,
                "ecg_mV": data,
                "sampling_frequency_hz": self.sampling_rate
            })
            
            # Simpan dengan metadata
            with open(fn, 'w') as f:
                f.write(f"# Session: {session_name}\n")
                f.write(f"# Start: {timestamp_start}\n")
                f.write(f"# Duration: {duration:.2f} s\n")
                f.write(f"# Sampling rate: {self.sampling_rate:.1f} Hz\n")
                f.write(f"# Total samples: {len(data)}\n")
                f.write(f"# R-peaks: {len(peaks)}\n")
                f.write(f"# LF: {lf:.6f}, HF: {hf:.6f}, Ratio: {ratio:.4f}\n")
                f.write(f"# Computation time: {computation_time:.4f} s\n")
                f.write(f"# Unit: mV\n") 
            
            # Append data
            df.to_csv(fn, mode='a', index=False)

            if len(peaks) > 0:
                peaks_fn = fn.replace('.csv', '_peaks.npy')
                np.save(peaks_fn, peaks)
                messagebox.showinfo("Saved", 
                                f"Data saved:\n{fn}\n\nPeaks: {peaks_fn}\n\nR-peaks: {len(peaks)}")
            else:
                messagebox.showinfo("Saved", 
                                f"Data saved:\n{fn}\n\nWarning: No R-peaks detected")
        
        except Exception as e:
            print(f"Error in save_data: {e}")
            traceback.print_exc()
            messagebox.showerror("Save Error", f"Error saat menyimpan data: {str(e)}")

    def _get_font(self, name, size, weight="normal"):
        """Get font with fallback"""
        try:
            return tkfont.Font(family=name, size=size, weight=weight)
        except Exception:
            return tkfont.Font(family="Helvetica", size=size, weight=weight)
    
    def _try_load_defaults(self):
        """Try to load default model and settings"""
        mp = "models/model_svm.joblib"
        if os.path.exists(mp):
            try:
                self.model = joblib.load(mp)
            except Exception:
                pass
        
        try:
            t = np.load("models/best_threshold.npy")
            self.best_threshold = float(t)
        except Exception:
            pass
        
        try:
            f = np.load("models/flip_flag.npy")
            self.flip_flag = bool(f[0]) if f.size > 0 else False
        except Exception:
            pass
    
    def _build_ui(self):
        """Build the complete UI"""
        container = ttk.Frame(self.master)
        container.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)
        
        # Left panel
        left_frame = tk.Frame(container, bg="#FFFFFF", width=260, relief=tk.FLAT)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left_frame.pack_propagate(False)
        self._build_left(left_frame)
        
        # Center panel
        center_frame = tk.Frame(container, bg="#F7F8FA")
        center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        self._build_center(center_frame)
        
        # Right panel
        right_frame = tk.Frame(container, bg="#FFFFFF", width=300, relief=tk.FLAT)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        right_frame.pack_propagate(False)
        self._build_right(right_frame)
        
        # Status bar
        self.status_var = tk.StringVar(value="Idle")
        status_bar = ttk.Label(self.master, textvariable=self.status_var, 
                              relief=tk.SUNKEN, anchor='w')
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def _build_left(self, frame):
        pad_y = 8
        
        tk.Label(frame, text="Session Name:", bg=self.btn_blue, fg="#000000", font=("Montserrat", 9, "bold")).pack(padx=13, pady=(6, 0))

        self.session_name_var = tk.StringVar()
        tk.Entry(frame, textvariable=self.session_name_var, width=22, font=("Montserrat", 10)).pack(padx=12, pady=(0, 10))
        ttk.Separator(frame, orient='horizontal').pack(fill='x', padx=8, pady=6)
        
        header = tk.Label(frame, text="Model Configuration", bg="#FFFFFF", font=self.font_bold)
        header.pack(anchor='nw', pady=(12, 6), padx=12)

        self.load_model_btn = tk.Button(frame, text="Load Model", bg=self.btn_blue, width=20, command=self._ask_load_model)
        self.load_model_btn.pack(padx=12, pady=(0, 6))
        self.model_status = tk.Label(frame, text="Status: Model loaded" if self.model else "Status: Model not loaded", bg="#FFFFFF")
        self.model_status.pack(anchor='w', padx=12, pady=(0, pad_y))
        ttk.Separator(frame, orient='horizontal').pack(fill='x', padx=8, pady=6)
        
        lbl = tk.Label(frame, text="Shimmer Connection", bg="#FFFFFF", font=self.font_bold)
        lbl.pack(anchor='nw', pady=(6, 4), padx=12)
        
        self.port_entry = ttk.Entry(frame, width=16, justify='center')
        self.port_entry.pack(anchor='center', padx=12)
        self.port_entry.insert(0, "COM5")
        
        self.connect_btn = tk.Button(frame, text="Connect Shimmer", bg=self.btn_blue,width=20, command=self.connect_shimmer)
        self.connect_btn.pack(padx=12, pady=(8, 6))
        
        self.conn_status = tk.Label(frame, text="Status: Not connected", bg="#FFFFFF")
        self.conn_status.pack(anchor='w', padx=12, pady=(0, pad_y))
        
        ttk.Separator(frame, orient='horizontal').pack(fill='x', padx=8, pady=6)
        
        lbl2 = tk.Label(frame, text="Detection Control", bg="#FFFFFF", font=self.font_bold)
        lbl2.pack(anchor='nw', pady=(6, 4), padx=12)
        
        self.start_btn = tk.Button(frame, text="Start", bg=self.btn_green, width=20, command=self.start)
        self.start_btn.pack(padx=12, pady=(4, 4))
        
        self.stop_btn = tk.Button(frame, text="Stop", bg=self.btn_red, width=20, command=self.stop)
        self.stop_btn.pack(padx=12, pady=(4, 4))
        
        self.classify_btn = tk.Button(frame, text="Classify Current\nWindow", bg="#FFD54F", fg="#000000",
                                      font=self.font_regular, width=14, height=2, command=self.classify_current)
        self.classify_btn.pack(padx=12, pady=(4, 4))
        
        self.load_file_btn = tk.Button(frame, text="Load ECG File", bg="#D3D3D3", width=20, command=self.load_csv)
        self.load_file_btn.pack(padx=12, pady=(4, 4))
        
        self.clear_btn = tk.Button(frame, text="Clear Visual", bg="#878484", width=20, command=self.clear_display)
        self.clear_btn.pack(padx=12, pady=(4, 8))

        self.save_btn = tk.Button(frame, text="Save Data", bg=self.btn_yellow, width=20, command=self.save_data)
        self.save_btn.pack(padx=12, pady=(4, 8))
        
        # Notes
        notes = ("Notes:\n- Serial expects one numeric value per line\n"
                "- Use good contact for reliable peaks\n"
                "- Model label 1 = Breast Cancer")
        
        tk.Label(frame, text=notes, bg="#FFFFFF", justify='left', 
                wraplength=220).pack(anchor='w', padx=12, pady=(10, 6))
    
    def _build_center(self, frame):
        fig = Figure(figsize=(7, 6), dpi=100)
        self.ax_ecg = fig.add_subplot(211)
        self.ax_psd = fig.add_subplot(212)
        fig.tight_layout(pad=3)
        
        self.canvas = FigureCanvasTkAgg(fig, master=frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.canvas.draw()
        self._draw_empty_plots()
    
    def _draw_empty_plots(self):
        self.ax_ecg.cla()
        self.ax_psd.cla()
        
        self.ax_ecg.set_title(f"ECG Signal (last {WIN_SEC}s)")
        self.ax_ecg.set_xlabel("Time (s)")
        self.ax_ecg.set_ylabel("Amplitude (mV)")
    
        self.ax_psd.set_title("Frequency Domain (PSD)")
        self.ax_psd.set_xlabel("Frequency (Hz)")
        self.ax_psd.set_ylabel("Power")
        
        self.canvas.draw()
    
    def _build_right(self, frame):
        tk.Label(frame, text="Result", bg="#FFFFFF", font=self.font_header).pack(pady=(12, 6))
        
        def make_card(parent, bg, title, height=90):
            shadow = tk.Frame(parent, bg="#D0D0D0")
            shadow.pack(padx=(14, 10), pady=(8, 8))
            
            card = tk.Frame(shadow, bg=bg, width=240, height=height, highlightbackground="#E0E0E0", highlightthickness=1)
            card.pack(padx=(0, 2), pady=(0, 2))
            card.pack_propagate(False)
            
            tk.Label(card, text=title, bg=bg, font=self.font_regular).pack(pady=(4, 0))
            value_label = tk.Label(card, text="-", bg=bg, font=self.font_bold)
            value_label.pack(expand=True)
            
            return value_label
        
        self.class_value = make_card(frame, "#AFCBFF", "Classification", height=90)
        self.confidence_value = make_card(frame, "#D6E9FF", "Cancer Probability", height=80)
        self.rpeaks_box = make_card(frame, "#C8E6C9", "R-Peaks", height=80)
        self.time_box = make_card(frame, "#FFF9C4", "Time Computation", height=80)
        
        # Info list
        info = tk.Frame(frame, bg="#FFFFFF")
        info.pack(anchor='nw', padx=12, pady=(12, 6), fill='x')
        
        self.fs_label = tk.Label(info, text=f"fs : {int(self.sampling_rate)}", bg="#FFFFFF")
        self.fs_label.pack(anchor='w', pady=3)
        
        self.lf_label = tk.Label(info, text="LF: -", bg="#FFFFFF")
        self.lf_label.pack(anchor='w', pady=3)
        
        self.hf_label = tk.Label(info, text="HF: -", bg="#FFFFFF")
        self.hf_label.pack(anchor='w', pady=3)
        
        self.ratio_label = tk.Label(info, text="LF/HF: -", bg="#FFFFFF")
        self.ratio_label.pack(anchor='w', pady=3)
        
        ttk.Separator(frame, orient='horizontal').pack(fill='x', padx=12, pady=8)
        
        self.status_label = tk.Label(frame, text="Status: Idle", bg="#FFFFFF", font=self.font_bold)
        self.status_label.pack(anchor='w', padx=12, pady=(6, 12))
    
    def _background_processor(self):
        while not self._stop_event.is_set():
            try:
                current_time = time.time()
                
                if current_time - self._last_processed_time < self.PROCESSING_INTERVAL:
                    time.sleep(0.1)
                    continue
                
                self._last_processed_time = current_time
                data = np.array(self.buffer, dtype=float)

                if len(data) < int(self.sampling_rate * 2):
                    time.sleep(0.2)
                    continue
                
                elapsed_total = time.time() - self.start_display_time
                
                # Tentukan window: 30 detik terakhir atau semua data jika < 30 detik
                if len(data) >= int(self.sampling_rate * WIN_SEC):
                    # Jika data >= 30 detik: ambil 30 detik terakhir
                    N = min(len(data), int(self.sampling_rate * WIN_SEC))
                    win = data[-N:]
                else:
                    # Jika data < 30 detik: ambil semua data
                    win = data.copy()

                # Buat array waktu yang sesuai
                t = np.arange(len(win)) / self.sampling_rate

                # Segment for R-peak detection
                seg_len = int(min(self.sampling_rate * 30, len(win)))
                seg = win[-seg_len:]
                tseg = np.arange(len(seg)) / self.sampling_rate
                
                # Detect R-peaks (heavy operation done in background)
                peaks, filtered = detect_r_peaks(seg, int(self.sampling_rate))
                
                if len(peaks) > 0:
                    rr, _ = rr_from_peaks(peaks, self.sampling_rate)
                    rr = rr[np.isfinite(rr) & (rr > 0)]
                    self.rr_intervals = rr
                
                # Downsample for plotting (reduce points)
                if len(win) > MAX_PLOT_POINTS:
                    step_win = max(1, len(win) // MAX_PLOT_POINTS)
                    win_plot = win[::step_win]
                    t_plot = t[::step_win]
                else:
                    win_plot = win
                    t_plot = t
                
                # PERBAIKAN: Downsampling untuk filtered dan peaks
                if len(filtered) > MAX_PLOT_POINTS:
                    step_filtered = max(1, len(filtered) // MAX_PLOT_POINTS)
                    filtered_plot = filtered[::step_filtered]
                    tseg_plot = tseg[::step_filtered]
                    
                    # PENTING: Konversi peaks ke indeks yang sudah di-downsample
                    if len(peaks) > 0:
                        peaks_plot = (peaks / step_filtered).astype(int)
                        # Filter peaks yang out-of-bounds
                        peaks_plot = peaks_plot[peaks_plot < len(filtered_plot)]
                    else:
                        peaks_plot = np.array([])
                else:
                    filtered_plot = filtered
                    tseg_plot = tseg
                    peaks_plot = peaks
                
                # Update plot data cache (thread-safe)
                with self._processing_lock:
                    self._plot_data = {
                        'win': win_plot.copy(),
                        't': t_plot.copy(),
                        'seg': seg,
                        'tseg': tseg_plot.copy(),
                        'filtered': filtered_plot.copy(),
                        'peaks': peaks_plot.copy(),
                        'peaks_original': peaks.copy(),
                        'ready': True
                    }
                
            except Exception as e:
                print(f"Background processing error: {e}")
                traceback.print_exc()
                time.sleep(0.5)
                continue

    def connect_shimmer(self):
        if self._shimmer is not None:
            messagebox.showinfo("Info", "Already connected to Shimmer.")
            return

        port = self.port_entry.get().strip()
        if not port:
            messagebox.showerror("Error", "Please enter COM port.")
            return

        # Update GUI state
        self.conn_status.config(text="Connecting...")
        self.status_var.set("Connecting to Shimmer...")
        self.status_label.config(text="Status: Connecting...")
        self.master.update_idletasks()

        # Jalankan koneksi di thread agar GUI tidak freeze
        threading.Thread(target=self._connect_shimmer_thread, args=(port,), daemon=True).start()


    def _connect_shimmer_thread(self, port):
        try:
            ser = serial.Serial(port, DEFAULT_BAUDRATE, timeout=None)
            shimmer = ShimmerBluetooth(ser)
            shimmer.initialize()

            def _stream_cb(pkt: DataPacket):
                try:
                    if EChannelType.EXG_ADS1292R_2_CH1_24BIT in pkt._values:
                        raw = pkt[EChannelType.EXG_ADS1292R_1_CH1_24BIT]
                        mV = (raw * SHIMMER_VREF / ((2**SHIMMER_ADC_BITS - 1) * ECG_GAIN)) * 1000.0
                        try:
                            self.ecg_queue.put_nowait(float(mV))
                        except queue.Full:
                            pass
                except Exception:
                    return

            shimmer.add_stream_callback(_stream_cb)
            shimmer.start_streaming()

            # --- Drop 1s of unstable data ---
            dropped = 0
            start_time = time.time()
            while time.time() - start_time < 0.5:
                try:
                    self.ecg_queue.get(timeout=0.05)
                    dropped += 1
                except queue.Empty:
                    continue

            with self.ecg_queue.mutex:
                self.ecg_queue.queue.clear()

            # Set shimmer object safely
            self._shimmer = shimmer

            # Update GUI safely via after()
            self.master.after(0, lambda: self._on_shimmer_connected(port, dropped))

        except Exception as e:
            self.master.after(0, lambda: self._on_shimmer_error(str(e)))

    def _on_shimmer_connected(self, port, dropped):
        self.conn_status.config(text=f"Connected: {port}")
        self.status_var.set(f"Connected (dropped {dropped} samples)")
        self.status_label.config(text="Status: Connected")
        self.sampling_rate = 128.0
        self.fs_label.config(text=f"fs : {int(self.sampling_rate)}")

    def _on_shimmer_error(self, error):
        messagebox.showerror("Connection Error", f"Failed to connect Shimmer:\n{error}")
        self.conn_status.config(text="Not connected")
        self.status_var.set("Idle")
        self.status_label.config(text="Status: Idle")
    
    def load_csv(self):
        fn = filedialog.askopenfilename(
            filetypes=[("All", "*.*"), ("CSV", "*.csv"), ("WFDB dat", "*.dat")]
        )
        
        if not fn:
            return

        ext = os.path.splitext(fn)[1].lower()
        
        try:
            if ext == ".csv":
                df = pd.read_csv(fn, comment='#')
            
                if "time_sec" in df.columns and "ecg_norm" in df.columns:
                    time_arr = df["time_sec"].to_numpy(float)
                    ecg = df["ecg_norm"].to_numpy(float)

                    dt = np.diff(time_arr)
                    fs = 1.0 / np.median(dt)
                    fs = float(fs)

                    self.sampling_rate = int(round(fs))

                    # if np.any(dt <= 0):
                    #     raise ValueError("Invalid or non-monotonic time_sec")

                    print(f"[INFO] Detected dataset: time_sec + ecg_norm, Fs={self.sampling_rate} Hz")
                    print("Duration(sec) =", time_arr[-1] - time_arr[0])
                    print("Median dt =", np.median(dt))
                    print("Estimated Fs =", round(1.0 / np.median(dt)))

                elif 'ECG(mV)' in df.columns:
                    ecg = df['ECG(mV)'].values 
                elif 'ecg_mV' in df.columns:
                    ecg = df['ecg_mV'].values 
                elif 'ecg_V' in df.columns:
                    ecg = df['ecg_V'].values * 1000.0 
                
                else:
                    numeric_cols = df.select_dtypes(include=[np.number]).columns
                    if len(numeric_cols) == 0:
                        messagebox.showerror("Format", "No numeric ECG column found")
                        return
                    ecg = df[numeric_cols[0]].to_numpy(float)

                # === Sampling rate fallback ===                   
                if "sampling_frequency_hz" in df.columns:
                    self.sampling_rate = float(df["sampling_frequency_hz"].iloc[0])
                elif not "time_s" in df.columns and "amplitude_mV" in df.columns:
                    self.sampling_rate = 128.0 
                    print("[WARNING] Fs not found. Using default 128 Hz")

            elif ext == ".dat":
                rec = wfdb.rdrecord(fn[:-4])
                ecg = rec.p_signal[:, 0]
                self.sampling_rate = float(rec.fs)
            
            else:
                messagebox.showerror("Format", "Unsupported file")
                return
                
        except Exception as e:
            messagebox.showerror("Load error", str(e))
            return
        
        if len(ecg) == 0:
            messagebox.showerror("Error", "No data loaded")
            return
        
        # Clear buffer and load data
        self.buffer.clear()
        self.buffer.extend(ecg.astype(float))

        self.fs_label.config(text=f"fs : {int(self.sampling_rate)}")
        messagebox.showinfo("Loaded", f"Loaded {len(ecg)} samples at {self.sampling_rate} Hz")

        self.start_display_time = time.time()

        try:
            data = np.array(self.buffer, dtype=float)
            N = min(len(data), int(self.sampling_rate * WIN_SEC))
            win = data[-N:]
            t = np.arange(len(win)) / self.sampling_rate

            seg_len = int(min(self.sampling_rate * 30, len(win)))
            seg = win[-seg_len:]
            tseg = np.arange(len(seg)) / self.sampling_rate

            peaks, filtered = detect_r_peaks(seg, int(self.sampling_rate))

            # Simpan ke cache agar _plot_update() bisa menggambar
            with self._processing_lock:
                self._plot_data = {
                    'win': win,
                    't': t,
                    'seg': seg,
                    'tseg': tseg,
                    'filtered': filtered,
                    'peaks': peaks,
                    'ready': True
                }

        except:
            messagebox.showwarning("Data too short", "ECG file must have at least 5 seconds of data.")

        self.running = True
        self._plot_update()
        self.running = False

        try:
            # Hitung R-peaks dan RR interval
            data = np.array(self.buffer, dtype=float)
            fs = int(self.sampling_rate)
            peaks, filtered = detect_r_peaks(data, fs)

            if len(peaks) > 2:
                rr, _ = rr_from_peaks(peaks, fs)
                rr = rr[np.isfinite(rr) & (rr > 0)]
                if len(rr) > 4:
                    lf, hf = compute_lf_hf_from_rr(rr)
                    ratio = lf / hf if hf > 0 else 0.0

                    # Simpan nilai ke label
                    self.lf_label.config(text=f"LF: {lf:.4f}")
                    self.hf_label.config(text=f"HF: {hf:.4f}")
                    self.ratio_label.config(text=f"LF/HF: {ratio:.4f}")

                    # --- Gambarkan PSD ---
                    self.ax_psd.cla()
                    t_rr = np.cumsum(np.concatenate(([0.0], rr)))[:-1]
                    inst_hr = 1.0 / rr
                    resample_fs = 4.0
                    t_uniform = np.arange(t_rr[0], t_rr[-1], 1.0 / resample_fs)
                    hr_interp = np.interp(t_uniform, t_rr, inst_hr)
                    hr_interp -= np.mean(hr_interp)

                    f, pxx = welch(hr_interp, fs=resample_fs, nperseg=min(256, len(hr_interp)))
                    pxx = np.clip(np.nan_to_num(pxx), 1e-10, None)

                    self.ax_psd.semilogy(f, pxx, linewidth=0.8)
                    self.ax_psd.axvspan(0.04, 0.15, color="green", alpha=0.2, label="LF (0.04-0.15 Hz)")
                    self.ax_psd.axvspan(0.15, 0.40, color="red", alpha=0.2, label="HF (0.15-0.40 Hz)")
                    self.ax_psd.set_xlim(0, 1.0)
                    self.ax_psd.set_xlabel("Frequency (Hz)")
                    self.ax_psd.set_ylabel("Power (1/Hz)")
                    self.ax_psd.set_title("Frequency Domain (PSD)")
                    self.ax_psd.legend(loc="lower right", fontsize=8)
                    self.ax_psd.grid(True, alpha=0.3)

                    self.canvas.draw_idle()
                    self._psd_drawn = True
        except Exception as e:
            print(f"PSD error after CSV load: {e}")

    def start(self):
        """Start data processing"""
        if self.running:
            return
        
        self.start_display_time = time.time()   
        self.running = True
        self.start_timestamp = time.time()
        self.start_time_str = time.strftime("%d_%m_%y_%M_%S", time.localtime(self.start_timestamp))

        self._stop_event.clear()

        with self._processing_lock:
            self._plot_data = {
                'win': np.array([]),
                't': np.array([]),
                'seg': np.array([]),
                'tseg': np.array([]),
                'filtered': np.array([]),
                'peaks': np.array([]),
                'ready': True  
            }

        # Start queue drain thread
        t1 = threading.Thread(target=self._drain_queue_to_buffer, daemon=True)
        t1.start()

        # Start background processing thread
        t2 = threading.Thread(target=self._background_processor, daemon=True)
        t2.start()
        
        self.status_var.set("Processing")
        self.status_label.config(text="Status: Processing")
    
    def stop(self):
        if not self.running:
            return
                
        self.running = False
        self._stop_event.set()

        self.status_var.set("Stopping...")
        self.status_label.config(text="Status: Stopping...")
        self.master.update_idletasks()

        try:
            with self.ecg_queue.mutex:
                self.ecg_queue.queue.clear()
        except Exception as e:
            print(f"Error clearing queue: {e}")

        time.sleep(0.5)

        self.status_var.set("Idle")
        self.status_label.config(text="Status: Idle")
        self.conn_status.config(text="Not connected")

    def show_acquisition_result(self):
        try:
            data = np.array(self.buffer, dtype=float)
            
            if len(data) == 0:
                messagebox.showwarning("No Data", "Tidak ada data yang berhasil direkam.")
                return
            
            duration = len(data) / self.sampling_rate
            
            # Basic info
            info_msg = f"Akuisisi selesai.\nDurasi: {duration:.1f} detik\nTotal sampel: {len(data)}"
            
            # Analisis jika data cukup
            if len(data) > int(self.sampling_rate * 30):
                try:
                    fs_int = int(self.sampling_rate)
                    peaks, _ = detect_r_peaks(data, fs_int)
                    
                    if len(peaks) > 2:
                        rr, _ = rr_from_peaks(peaks, self.sampling_rate)
                        
                        if len(rr) > 0:
                            lf, hf = compute_lf_hf_from_rr(rr)
                            ratio = lf / hf if hf > 0 else 0
                            
                            # Update UI
                            self.lf_label.config(text=f"LF: {lf:.4f}")
                            self.hf_label.config(text=f"HF: {hf:.4f}")
                            self.ratio_label.config(text=f"LF/HF: {ratio:.4f}")
                            self.rpeaks_box.config(text=f"{len(peaks)}")
                            
                            info_msg += f"\n\nAnalisis HRV:"
                            info_msg += f"\nR-peaks: {len(peaks)}"
                            info_msg += f"\nLF: {lf:.4f}"
                            info_msg += f"\nHF: {hf:.4f}"
                            info_msg += f"\nLF/HF: {ratio:.4f}"
                        else:
                            info_msg += "\n\nTidak ada RR interval valid."
                    else:
                        info_msg += "\n\nTerlalu sedikit R-peaks terdeteksi."
                except Exception as e:
                    print(f"Error dalam analisis: {e}")
                    traceback.print_exc()
                    info_msg += f"\n\nError saat analisis: {str(e)}"
            else:
                info_msg += "\n\nData terlalu pendek untuk analisis lengkap."
            
            messagebox.showinfo("Acquisition Complete", info_msg)
            
        except Exception as e:
            print(f"Error in show_acquisition_result: {e}")
            traceback.print_exc()
            messagebox.showerror("Error", f"Error menampilkan hasil: {str(e)}")   

    def _drain_queue_to_buffer(self):
        acquisition_start = time.time()
        last_gui_update = time.time()

        while not self._stop_event.is_set():
            try:
                val = self.ecg_queue.get(timeout=0.1)
                self.buffer.append(val)
                
                # Periodic GUI update untuk prevent freezing
                current_time = time.time()
                if current_time - last_gui_update > 1.0:
                    elapsed = current_time - acquisition_start
                    remaining = max(0, ACQUISITION_DURATION - elapsed)
                    # Schedule GUI update safely
                    self.master.after(0, lambda r=remaining: 
                        self.status_var.set(f"Recording... {int(r)}s remaining"))
                    last_gui_update = current_time
                
                # Check duration
                elapsed = time.time() - acquisition_start
                if elapsed >= ACQUISITION_DURATION:
                    self._stop_event.set()
                    # Add small delay before GUI update
                    time.sleep(0.2)
                    self.master.after(0, self._on_acquisition_complete)
                    break
                    
            except queue.Empty:
                # Check if still should be running
                if time.time() - acquisition_start > ACQUISITION_DURATION + 5:
                    self._stop_event.set()
                    self.master.after(0, lambda: messagebox.showwarning(
                        "Timeout", "Acquisition timed out"))
                    break
                continue
            except Exception as e:
                print(f"Queue drain error: {e}")
                self._stop_event.set()
                self.master.after(0, lambda: messagebox.showerror(
                    "Error", f"Data acquisition error: {e}"))
                break

    def _on_acquisition_complete(self):
        self.stop()
        self.show_acquisition_result()

    def _schedule_plot(self):
        if self.running:
            self._plot_update()
    
        # Schedule next update
        self._plot_after_id = self.master.after(PLOT_UPDATE_MS, self._schedule_plot)
   
    def _plot_update(self):
        # Check if processed data is ready
        with self._processing_lock:
            if not self._plot_data['ready']:
                print("Plot data not ready")
                return
            
            # Copy data from cache
            plot_data = self._plot_data.copy()
                
        # Quick render from pre-processed data
        try:
            # Plot ECG
            self.ax_ecg.cla()
            
            if len(plot_data['win']) > 0:
                self.ax_ecg.plot(plot_data['t'], plot_data['win'], linewidth=0.8, color='steelblue', label='ECG')
                
                # Plot R-peaks - PERBAIKAN UTAMA DI SINI
                if len(plot_data['peaks']) > 0 and len(plot_data['seg']) > 0:
                    # Pastikan peaks valid
                    valid_peaks = plot_data['peaks'][plot_data['peaks'] < len(plot_data['seg'])]
                    
                    if len(valid_peaks) > 0:
                        # Plot peaks pada sinyal filtered yang sudah di-offset ke posisi yang benar
                        peaks_time = plot_data['tseg'][valid_peaks]
                        peaks_amp = plot_data['seg'][valid_peaks]
                        
                        self.ax_ecg.plot(peaks_time, peaks_amp, 'ro', markersize=5, label='R-peaks', zorder=5)
                
                # Calculate elapsed time
                now = time.time()
                elapsed_since_start = now - self.start_display_time
                
                # Update time labels
                if len(plot_data['t']) > 0:
                    t_start_rel = max(0, elapsed_since_start - WIN_SEC)
                    t_labels_rel = [t_start_rel, elapsed_since_start]

                    def fmt_seconds(sec):
                        m = int(sec // 60)
                        s = int(sec % 60)
                        return f"{m:02d}:{s:02d}"

                    t_labels_fmt = [fmt_seconds(t) for t in t_labels_rel]

                    self.ax_ecg.set_xlim(plot_data['t'][0], plot_data['t'][-1])
                    self.ax_ecg.set_xticks([plot_data['t'][0], plot_data['t'][-1]])
                    self.ax_ecg.set_xticklabels(t_labels_fmt)
                
                self.ax_ecg.set_title("ECG Signal (last 30 s)")
                self.ax_ecg.set_xlabel("Elapsed Time (mm:ss)")
                self.ax_ecg.set_ylabel("Amplitude (mV)")
                self.ax_ecg.legend(loc='lower right')
                self.ax_ecg.grid(True, alpha=0.3, linewidth=0.5)
            else:
                # Jika belum ada data
                self.ax_ecg.text(0.5, 0.5, "Waiting for data...", ha='center', va='center', transform=self.ax_ecg.transAxes)
            
            # Bottom plot stays empty (only updates on classify)
            if not hasattr(self, '_psd_drawn'):
                self.ax_psd.cla()
                self.ax_psd.text(0.5, 0.5, "Press 'Classify' to show PSD", 
                                 ha='center', va='center', fontsize=10, 
                                 transform=self.ax_psd.transAxes)
                self.ax_psd.set_title("Frequency Domain (PSD)")
            
            # Non-blocking draw
            self.canvas.draw_idle()
            
        except Exception as e:
            print(f"Plot update error: {e}")
            traceback.print_exc()
        
    def _update_plots_once(self):
        """Force single plot update"""
        self._last_plot_len = 0  # Force update
        self._plot_update()
    
    def classify_current(self):
        """Classify current ECG window"""

        start_time = time.time()
        data = np.array(self.buffer, dtype=float)
        
        if len(data) < int(5 * self.sampling_rate):
            messagebox.showwarning("Insufficient data", "Need >= 5 seconds to compute features.")
            return
        
        # Use up to 5 minutes
        sec_window = min(300, int(len(data) / self.sampling_rate))
        segN = int(sec_window * self.sampling_rate)
        ecg_segment = data[-segN:] - np.mean(data[-segN:])
        
        # Detect peaks
        peaks_idx, _ = detect_r_peaks(ecg_segment, int(self.sampling_rate))
        
        if len(peaks_idx) < 3:
            messagebox.showwarning("R peaks", "Too few R peaks detected.")
            return
        
        rr, _ = rr_from_peaks(peaks_idx, self.sampling_rate)
        rr = rr[np.isfinite(rr) & (rr > 0)]
        
        if len(rr) < 3:
            messagebox.showwarning("Invalid RR", "Too few valid RR intervals.")
            return
        
        lf, hf = compute_lf_hf_from_rr(rr)
        ratio = lf / hf if hf > 0 else 0.0
        
        # Update metrics
        self.rpeaks_box.config(text=f"{len(peaks_idx)}")
        self.fs_label.config(text=f"fs : {int(self.sampling_rate)}")
        self.lf_label.config(text=f"LF: {lf:.4f}")
        self.hf_label.config(text=f"HF: {hf:.4f}")
        self.ratio_label.config(text=f"LF/HF: {ratio:.4f}")
        
        if self.model is None:
            messagebox.showerror("Model", "Model not loaded.")
            return
        
        # Predict
        features = np.array([[lf, hf, ratio]])
        
        try:
            proba = self.model.predict_proba(features)[0]
            
            if self.flip_flag:
                proba = 1 - proba
            
            classes = getattr(self.model, 'classes_', None)
            if classes is not None and 1 in classes:
                idx = int(np.where(classes == 1)[0][0])
            else:
                idx = 1 if len(proba) > 1 else 0
            
            prob_pos = float(proba[idx])
            pred = 1 if prob_pos >= self.best_threshold else 0
            
            label_text = "Breast Cancer" if pred == 1 else "Control"
            self.class_value.config(text=label_text)
            self.confidence_value.config(text=f"{prob_pos:.3f}")
            
        except Exception as e:
            messagebox.showerror("Prediction error", str(e))
            return
        
        self.ax_psd.cla()
        rr = self.rr_intervals
        if len(rr) > 4:
            try:
                t_rr = np.cumsum(np.concatenate(([0.0], rr)))[:-1]
                inst_hr = 1.0 / rr
                resample_fs = 4.0
                t_uniform = np.arange(t_rr[0], t_rr[-1], 1.0 / resample_fs)
                hr_interp = np.interp(t_uniform, t_rr, inst_hr)
                hr_interp = hr_interp - np.mean(hr_interp)

                f, pxx = welch(hr_interp, fs=resample_fs, nperseg=min(256, len(hr_interp)))
                pxx = np.clip(np.nan_to_num(pxx), 1e-10, None)

                self.ax_psd.semilogy(f, pxx, linewidth=0.8)
                self.ax_psd.axvspan(0.04, 0.15, color="green", alpha=0.2, label="LF (0.04-0.15 Hz)")
                self.ax_psd.axvspan(0.15, 0.40, color="red", alpha=0.2, label="HF (0.15-0.40 Hz)")
                self.ax_psd.set_xlim(0, 1.0)
                self.ax_psd.set_xlabel("Frequency (Hz)")
                self.ax_psd.set_ylabel("Power (1/Hz)")
                self.ax_psd.set_title("Frequency Domain (PSD)")
                self.ax_psd.grid(True, alpha=0.3)
                self.ax_psd.legend(loc="upper right", fontsize=8)
                self.canvas.draw_idle()
                self._psd_drawn = True 

            except Exception as e:
                print(f"PSD update error: {e}")

        elapsed = time.time() - start_time
        self.time_box.config(text=f"{elapsed:.4f} s")
    
    def _ask_load_model(self):
        """Load model from file"""
        fn = filedialog.askopenfilename(
            filetypes=[("joblib", "*.joblib"), ("All", "*.*")]
        )
        
        if not fn:
            return
        
        try:
            self.model = joblib.load(fn)
            self.model_status.config(text=f"Model loaded: {os.path.basename(fn)}")
            messagebox.showinfo("Model", "Model loaded successfully")
        except Exception as e:
            messagebox.showerror("Model load error", str(e))
    
    def on_close(self):
        """Cleanup on window close"""
        self.stop()
        
        if self._plot_after_id:
            self.master.after_cancel(self._plot_after_id)
        
        self.master.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = ECGApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()