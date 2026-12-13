"""Live microphone insect detector using a local mathematical reference database."""
import queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox

import numpy as np
import sounddevice as sd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from dsp import analyze, REFERENCE_DATABASE

BG = "#09111f"
CARD = "#111d31"
TEXT = "#f3f7ff"
GREEN = "#58d68d"


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Insect Sound Detector • Live Microphone")
        self.geometry("1050x780")
        self.minsize(760, 600)
        self.configure(bg=BG)

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("TButton", font=("Arial", 12), padding=10)

        self.stream = None
        self.session = None
        self.worker = None
        self.sr = 44100
        self.results = queue.Queue(maxsize=2)

        header = ttk.Frame(self, padding=18)
        header.pack(fill="x")
        ttk.Label(header, text="INSECT SOUND DETECTOR",
                  font=("Arial", 23, "bold")).pack(anchor="w")
        ttk.Label(
            header,
            text="Live microphone • Reference-database matching • Mathematical DSP only"
        ).pack(anchor="w", pady=5)

        buttons = ttk.Frame(self, padding=(18, 0))
        buttons.pack(fill="x")
        self.play_button = ttk.Button(buttons, text="▶ Play", command=self.start)
        self.play_button.pack(side="left", padx=(0, 10))
        self.stop_button = ttk.Button(
            buttons, text="■ Stop", command=self.stop, state="disabled"
        )
        self.stop_button.pack(side="left")
        ttk.Label(buttons, text="Play = start listening; Stop = stop listening").pack(
            side="left", padx=15
        )

        self.label = tk.StringVar(value="Insect detected: —")
        ttk.Label(self, textvariable=self.label, font=("Arial", 19, "bold"),
                  wraplength=950).pack(anchor="w", padx=18, pady=(18, 4))
        self.frequency = tk.StringVar(value="Dominant frequency: — Hz")
        ttk.Label(self, textvariable=self.frequency, font=("Arial", 24, "bold"),
                  foreground=GREEN).pack(anchor="w", padx=18)
        self.reason = tk.StringVar(value="Press Play to use the default microphone.")
        ttk.Label(self, textvariable=self.reason, wraplength=950).pack(
            anchor="w", padx=18, pady=8
        )

        counts = "  •  ".join(
            f"{name}: {len(rows)} references"
            for name, rows in REFERENCE_DATABASE.items()
        )
        self.database_status = tk.StringVar(value="Reference database loaded • " + counts)
        ttk.Label(self, textvariable=self.database_status, wraplength=950).pack(
            anchor="w", padx=18, pady=(0, 8)
        )

        self.fig = Figure(figsize=(9, 4), facecolor=BG, layout="constrained")
        self.ax_wave = self.fig.add_subplot(211)
        self.ax_freq = self.fig.add_subplot(212)
        for ax in (self.ax_wave, self.ax_freq):
            ax.set_facecolor(CARD)
            ax.tick_params(colors=TEXT)
            for spine in ax.spines.values():
                spine.set_color("#607080")
            ax.xaxis.label.set_color(TEXT)
            ax.yaxis.label.set_color(TEXT)

        self.ax_wave.set_title("Microphone waveform — original audio", color=TEXT)
        self.ax_wave.set_xlabel("Time before now (s)")
        self.ax_wave.set_ylabel("Amplitude (full scale)")
        self.ax_wave.set_xlim(-0.1, 0)
        self.ax_wave.set_ylim(-1, 1)
        self.wave_line, = self.ax_wave.plot([], [], color=GREEN, lw=0.8)

        self.ax_freq.set_title("Frequency spectrum", color=TEXT)
        self.ax_freq.set_xlabel("Frequency (Hz)")
        self.ax_freq.set_ylabel("STFT power (dB/bin)")
        self.ax_freq.set_xlim(0, 12000)
        self.ax_freq.set_ylim(-130, 0)
        self.freq_line, = self.ax_freq.plot([], [], color="#56b4ff", lw=0.8)
        self.marker = self.ax_freq.axvline(0, color="#ffd166", alpha=0)

        self.canvas = FigureCanvasTkAgg(self.fig, self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=18)
        self.status = tk.StringVar(value="Stopped")
        ttk.Label(self, textvariable=self.status).pack(anchor="w", padx=18, pady=5)
        ttk.Label(
            self,
            text=("Only Bee, Cricket, and Mosquito are reference categories. "
                  "Unknown Insect is used when a match is weak or ambiguous. "
                  "Background sounds can still cause false or missed matches."),
            wraplength=980
        ).pack(anchor="w", padx=18, pady=(0, 12))

        self.protocol("WM_DELETE_WINDOW", self.close)
        self.after(80, self.poll)

    def start(self):
        if self.stream:
            return
        try:
            device = sd.query_devices(kind="input")
            self.sr = int(device["default_samplerate"])
            if self.sr < 8000:
                raise ValueError("Microphone needs a sample rate of at least 8000 Hz.")

            blocks = queue.Queue(maxsize=64)
            stop_event = threading.Event()
            token = object()
            self.session = (token, stop_event)

            def callback(data, frames, time_info, status):
                try:
                    blocks.put_nowait((data[:, 0].copy(), str(status)))
                except queue.Full:
                    pass

            stream = sd.InputStream(
                samplerate=self.sr, channels=1, blocksize=2048, callback=callback
            )
            stream.start()
            self.stream = stream
            self.worker = threading.Thread(
                target=self.work, args=(blocks, stop_event, token, self.sr), daemon=True
            )
            self.worker.start()

            self.play_button.configure(state="disabled")
            self.stop_button.configure(state="normal")
            self.label.set("Insect detected: Listening…")
            self.frequency.set("Dominant frequency: — Hz")
            self.reason.set("Collecting microphone audio for reference comparison…")
            self.status.set(f"Listening • {self.sr} Hz • {device['name']}")
        except Exception as exc:
            if "stream" in locals():
                stream.close()
            self.stream = None
            self.session = None
            messagebox.showerror(
                "Microphone",
                f"{exc}\n\nCheck microphone permissions and the default input device."
            )

    def work(self, blocks, stop_event, token, sample_rate):
        audio = np.empty(0, dtype=np.float32)
        since = 0
        warning = ""
        votes = []

        while not stop_event.is_set():
            try:
                chunk, status = blocks.get(timeout=0.2)
            except queue.Empty:
                continue

            if status:
                warning = status
            if blocks.qsize() > 16:
                while not blocks.empty():
                    try:
                        blocks.get_nowait()
                    except queue.Empty:
                        break
                audio = np.empty(0, dtype=np.float32)
                since = 0
                votes = []
                warning = "Processing backlog; timing reset"
                continue

            audio = np.concatenate((audio, chunk))[-int(sample_rate * 4):]
            since += len(chunk)
            if len(audio) < sample_rate or since < sample_rate * 0.5:
                continue
            since = 0

            try:
                result = analyze(audio, sample_rate)
                votes.append(result.label)
                votes = votes[-3:]
                stable = len(audio) >= sample_rate * 3 and len(votes) == 3 and len(set(votes)) == 1
                waveform = audio[-int(sample_rate * 0.1):].copy()
                value = (
                    token, result, waveform, stable, warning,
                    len(audio) / sample_rate, np.max(np.abs(audio)) >= 0.999
                )
                try:
                    self.results.put_nowait(value)
                except queue.Full:
                    try:
                        self.results.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        self.results.put_nowait(value)
                    except queue.Full:
                        pass
            except Exception as exc:
                warning = str(exc)

    def poll(self):
        latest = None
        while True:
            try:
                latest = self.results.get_nowait()
            except queue.Empty:
                break

        if latest and self.session and latest[0] is self.session[0]:
            _, result, waveform, stable, warning, duration, clipping = latest
            self.wave_line.set_data(
                np.arange(-len(waveform), 0) / self.sr, waveform
            )
            self.freq_line.set_data(result.frequencies, result.spectrum_db)
            self.ax_freq.set_xlim(0, min(12000, self.sr / 2))

            if stable:
                self.label.set("Insect detected: " + result.label)
            else:
                self.label.set(
                    "Insect detected: " +
                    ("Checking match…" if result.label != "Unknown Insect" else "Unknown Insect")
                )

            if result.label != "Unknown Insect" and result.dominant is not None:
                self.frequency.set(f"Dominant frequency: {result.dominant:.1f} Hz")
                self.marker.set_xdata([result.dominant, result.dominant])
                self.marker.set_alpha(0.8)
            else:
                self.frequency.set("Dominant frequency: — Hz")
                self.marker.set_alpha(0)

            self.reason.set(result.reason)
            self.status.set(
                f"Listening • {self.sr} Hz • {duration:.1f} s rolling window"
                + (" • Input clipping" if clipping else "")
                + (" • " + warning if warning else "")
            )
            self.canvas.draw_idle()

        self.after(80, self.poll)

    def stop(self):
        if self.session:
            self.session[1].set()
        self.session = None
        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        self.play_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.status.set("Stopped • Last plots retained")
        self.label.set("Insect detected: — (stopped)")
        self.frequency.set("Dominant frequency: — Hz")
        self.marker.set_alpha(0)
        self.canvas.draw_idle()

    def close(self):
        self.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
