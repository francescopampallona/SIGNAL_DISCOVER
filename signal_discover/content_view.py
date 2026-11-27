"""Content preview controls. Rendering and playback stay on the Tk thread."""
from pathlib import Path
import math
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

from .audio_content import write_wav
from .playback import AudioPlayer


class ContentPanel(ttk.Frame):
    def __init__(self, parent, retry, start_live=None, stop_live=None, on_volume=None):
        super().__init__(parent, style="Panel.TFrame", padding=10)
        self.result = None
        self.player = AudioPlayer()
        self._start_live = start_live
        self._stop_live = stop_live
        self._on_volume = on_volume
        self._live_available = False
        self._live_wide_fm = False
        self._radio_metadata = {}
        self.live_state = "idle"
        self.video_timer = None
        self.video_index = 0
        self.video_image = None
        self._closed = False
        # The detail tab can be shorter than the controls plus a complete 4:3
        # video frame. Keep the entire preview reachable at the minimum window.
        background = ttk.Style(self).lookup("Panel.TFrame", "background") or "#213149"
        self.canvas = tk.Canvas(self, highlightthickness=0, background=background, width=1, height=1)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.scrollbar.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = ttk.Frame(self.canvas, style="Panel.TFrame")
        self.body_window = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._body_configured)
        self.canvas.bind("<Configure>", self._viewport_configured)
        self.bind("<Destroy>", self._destroyed, add="+")
        self.status = tk.StringVar(value="Seleziona una frequenza per cercare contenuti decodificabili.")
        self.volume = tk.DoubleVar(value=25.)
        self._volume_trace = self.volume.trace_add("write", self._volume_changed)
        self.live_status = tk.StringVar(value="Ascolto live inattivo.")
        self.live_mode = tk.StringVar(value="Modalità: —")
        live_controls = ttk.Frame(self.body, style="Panel.TFrame")
        live_controls.pack(fill="x", pady=(0, 4))
        self.live_start_button = ttk.Button(live_controls, text="Avvia ascolto live",
                                            command=self._request_live_start, state="disabled")
        self.live_start_button.pack(side="left", padx=(0, 5))
        self.live_stop_button = ttk.Button(live_controls, text="Ferma ascolto",
                                           command=self._request_live_stop, state="disabled")
        self.live_stop_button.pack(side="left", padx=(0, 10))
        ttk.Label(live_controls, textvariable=self.live_mode, style="Muted.TLabel").pack(side="left")
        self.live_status_label = ttk.Label(self.body, textvariable=self.live_status,
                                           style="Muted.TLabel", wraplength=900)
        self.live_status_label.pack(anchor="w", pady=(0, 10))
        self.radio_metadata_status = tk.StringVar(value="Dati radio")
        self.station_name = tk.StringVar(value="Nome stazione: —")
        self.radio_pi = tk.StringVar(value="PI: —")
        self.stereo_status = tk.StringVar(value="Stereo/mono: —")
        self.pilot_status = tk.StringVar(value="")
        self.radio_frame = ttk.Frame(self.body, style="Panel.TFrame")
        self.radio_frame.pack(fill="x", pady=(0, 10))
        ttk.Label(self.radio_frame, textvariable=self.radio_metadata_status, style="Muted.TLabel").pack(anchor="w")
        radio_indicators = ttk.Frame(self.radio_frame, style="Panel.TFrame")
        radio_indicators.pack(fill="x")
        ttk.Label(radio_indicators, textvariable=self.stereo_status, style="Section.TLabel").pack(side="left")
        ttk.Label(radio_indicators, textvariable=self.pilot_status, style="Muted.TLabel").pack(side="left", padx=10)
        ttk.Label(radio_indicators, textvariable=self.radio_pi, style="Muted.TLabel").pack(side="right")
        self.station_label = ttk.Label(self.radio_frame, textvariable=self.station_name,
                                        style="Section.TLabel", wraplength=900)
        self.station_label.pack(anchor="w", pady=(3, 4))
        radio_text_frame = ttk.Frame(self.radio_frame, style="Panel.TFrame")
        radio_text_frame.pack(fill="x")
        self.radio_text = tk.Text(radio_text_frame, height=3, wrap="word", bg="#213149", fg="#e7edf7",
                                  font=("Segoe UI", 10), relief="flat", padx=10, pady=6, state="disabled")
        self.radio_text_scrollbar = ttk.Scrollbar(radio_text_frame, orient="vertical", command=self.radio_text.yview)
        self.radio_text.configure(yscrollcommand=self.radio_text_scrollbar.set)
        self.radio_text.pack(side="left", fill="both", expand=True)
        self.radio_text_scrollbar.pack(side="right", fill="y")
        self._text(self.radio_text, "RadioText: —")
        controls = ttk.Frame(self.body, style="Panel.TFrame")
        controls.pack(fill="x")
        self.retry_button = ttk.Button(controls, text="Riprova contenuto", command=retry, state="disabled")
        self.retry_button.pack(side="left")
        ttk.Label(controls, text="Volume", style="Muted.TLabel").pack(side="left", padx=(20, 5))
        ttk.Scale(controls, from_=0, to=100, variable=self.volume, length=120).pack(side="left")
        self.status_label = ttk.Label(self.body, textvariable=self.status, style="Section.TLabel", wraplength=900)
        self.status_label.pack(anchor="w", pady=(10, 6))
        media = ttk.Frame(self.body, style="Panel.TFrame")
        media.pack(fill="x", pady=(0, 8))
        self.audio_button = ttk.Button(media, text="Ascolta anteprima", command=self.play_audio, state="disabled")
        self.stop_button = ttk.Button(media, text="Ferma riproduzione", command=self.stop, state="disabled")
        self.wav_button = ttk.Button(media, text="Salva WAV", command=self.save_audio, state="disabled")
        self.text_button = ttk.Button(media, text="Salva testo", command=self.save_text, state="disabled")
        self.video_button = ttk.Button(media, text="Riproduci video", command=self.play_video, state="disabled")
        self.gif_button = ttk.Button(media, text="Salva GIF", command=self.save_video, state="disabled")
        for index, button in enumerate((self.audio_button, self.stop_button, self.wav_button,
                                         self.text_button, self.video_button, self.gif_button)):
            button.grid(row=index // 3, column=index % 3, sticky="ew", padx=(0, 5), pady=2)
            media.columnconfigure(index % 3, weight=1)
        notes_frame = ttk.Frame(self.body, style="Panel.TFrame")
        notes_frame.pack(fill="x", pady=(0, 8))
        self.notes = tk.Text(notes_frame, height=5, wrap="word", bg="#213149", fg="#e7edf7",
                             font=("Segoe UI", 10), relief="flat", padx=10, pady=8, state="disabled")
        self.notes_scrollbar = ttk.Scrollbar(notes_frame, orient="vertical", command=self.notes.yview)
        self.notes.configure(yscrollcommand=self.notes_scrollbar.set)
        self.notes.pack(side="left", fill="both", expand=True)
        self.notes_scrollbar.pack(side="right", fill="y")
        self.transcript_frame = ttk.Frame(self.body, style="Panel.TFrame")
        ttk.Label(self.transcript_frame, text="Messaggi decodificati · CRC verificato", style="Section.TLabel").pack(anchor="w")
        self.transcript = tk.Text(self.transcript_frame, height=7, wrap="word", bg="#213149", fg="#e7edf7",
                                  font=("Consolas", 10), relief="flat", padx=10, pady=8, state="disabled")
        scrollbar = ttk.Scrollbar(self.transcript_frame, command=self.transcript.yview)
        self.transcript.configure(yscrollcommand=scrollbar.set)
        self.transcript.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.video_label = ttk.Label(self.body, anchor="center")
        self._text(self.notes, "Decoder disponibili: audio AM/FM, testo AX.25 AFSK1200 e video analogico "
                   "PAL/NTSC in bianco e nero. Gli altri formati possono restare non determinabili. "
                   "Scegli Avvia ascolto live oppure Ascolta anteprima per avviare l’audio.")
        self._bind_scrolling(self.canvas)

    def set_live_available(self, available, mode=""):
        """Set receiver eligibility independently of short preview detection."""
        self._live_available = bool(available)
        self._live_wide_fm = "fm larga" in mode.casefold() or "wfm" in mode.casefold()
        self.live_mode.set(f"Modalità: {mode}" if mode else "Modalità: —")
        self._update_live_buttons()
        self._refresh_radio_metadata()

    def set_radio_metadata(self, metadata):
        """Render a current decoder snapshot; empty fields replace old values.

        PS/RadioText strings must already be complete and verified by the RDS
        decoder. This view never infers a station name from frequency or PI.
        """
        self._radio_metadata = dict(metadata) if isinstance(metadata, dict) else {}
        rds = self._radio_metadata.get("rds")
        self._radio_metadata["rds"] = dict(rds) if isinstance(rds, dict) else {}
        self._refresh_radio_metadata()

    def clear_radio_metadata(self):
        self._radio_metadata = {}
        self._refresh_radio_metadata()

    def _refresh_radio_metadata(self):
        receiving = self._live_active() and self._live_wide_fm
        metadata = self._radio_metadata
        rds = metadata.get("rds", {})
        self.radio_metadata_status.set("Dati radio ricevuti" if receiving else
                                       "Ultimi dati ricevuti" if metadata else "Dati radio")
        empty = "in attesa RDS" if receiving else "non ricevuto" if metadata else "—"
        name, text = rds.get("station_name", ""), rds.get("radio_text", "")
        name = name.strip() if isinstance(name, str) else ""
        text = text.strip() if isinstance(text, str) else ""
        self.station_name.set("Nome stazione: " + (name or empty))
        radio_text = "RadioText: " + (text or empty)
        if self.radio_text.get("1.0", "end-1c") != radio_text:
            self._text(self.radio_text, radio_text)
        pi = rds.get("pi")
        if isinstance(pi, int) and not isinstance(pi, bool) and 0 <= pi <= 0xFFFF:
            pi = f"{pi:04X}"
        elif isinstance(pi, str):
            pi = pi.strip().upper().removeprefix("0X")
            pi = pi.zfill(4) if 1 <= len(pi) <= 4 and all(char in "0123456789ABCDEF" for char in pi) else ""
        else:
            pi = ""
        self.radio_pi.set("PI: " + (pi or "—"))
        try:
            blend = float(metadata.get("stereo_blend", 0.))
        except (TypeError, ValueError):
            blend = 0.
        stereo = bool(metadata.get("stereo_locked")) and math.isfinite(blend) and blend > 0
        self.stereo_status.set("Stereo" if stereo else "Mono · pilota non agganciato"
                               if receiving or metadata else "Stereo/mono: —")
        try:
            pilot = float(metadata.get("pilot_snr_db"))
        except (TypeError, ValueError):
            pilot = math.nan
        self.pilot_status.set(f"Pilota: {pilot:.1f} dB" if math.isfinite(pilot) else "")

    def set_live_state(self, state, message=""):
        """Called on the Tk thread by the receiver coordinator."""
        defaults = {"idle": "Ascolto live inattivo.",
                    "pending": "Ascolto live in attesa del ricevitore…",
                    "playing": "Ascolto live in corso.",
                    "stopping": "Arresto dell’ascolto live…",
                    "error": "Ascolto live non disponibile."}
        if state not in defaults:
            raise ValueError("Stato dell’ascolto live non valido.")
        self.live_state = state
        self.live_status.set(message or defaults[state])
        if self._live_active():
            self.stop()
        self._update_live_buttons()
        self._refresh_radio_metadata()

    def _live_active(self):
        return self.live_state in ("pending", "playing", "stopping")

    def _update_live_buttons(self):
        active = self._live_active()
        self.live_start_button.configure(state="normal" if self._live_available and self._start_live is not None
                                         and not active else "disabled")
        self.live_stop_button.configure(state="normal" if self._stop_live is not None
                                        and self.live_state in ("pending", "playing") else "disabled")
        audio = self.result is not None and self.result.audio is not None
        video = self.result is not None and self.result.video is not None and bool(self.result.video.frames)
        self.audio_button.configure(state="normal" if audio and not active else "disabled")
        self.video_button.configure(state="normal" if video and not active else "disabled")

    def _request_live_start(self):
        if not self._live_available or self._start_live is None or self._live_active():
            return
        self.set_live_state("pending")
        try:
            self._start_live()
        except (OSError, RuntimeError, ValueError) as exc:
            self.set_live_state("error", str(exc))

    def _request_live_stop(self):
        if self._stop_live is None or self.live_state not in ("pending", "playing"):
            return
        self.set_live_state("stopping")
        try:
            self._stop_live()
        except (OSError, RuntimeError, ValueError) as exc:
            self.set_live_state("error", str(exc))

    def _volume_level(self):
        return max(0., min(1., self.volume.get() / 100))

    def _volume_changed(self, *_args):
        if self._on_volume is not None:
            self._on_volume(self._volume_level())

    def _body_configured(self, _event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _viewport_configured(self, event):
        self.canvas.itemconfigure(self.body_window, width=event.width)
        self.status_label.configure(wraplength=max(100, event.width - 10))
        self.live_status_label.configure(wraplength=max(100, event.width - 10))
        self.station_label.configure(wraplength=max(100, event.width - 10))

    def _bind_scrolling(self, widget):
        # Text boxes retain their own scrolling; all other preview surfaces
        # scroll the full panel without global bindings affecting other tabs.
        if not isinstance(widget, tk.Text):
            widget.bind("<MouseWheel>", self._scroll, add="+")
            widget.bind("<Button-4>", self._scroll, add="+")
            widget.bind("<Button-5>", self._scroll, add="+")
        for child in widget.winfo_children():
            self._bind_scrolling(child)

    def _scroll(self, event):
        if self.canvas.yview() != (0., 1.):
            step = (-1 if event.delta > 0 else 1) if event.delta else (-1 if event.num == 4 else 1)
            self.canvas.yview_scroll(step, "units")
        return "break"

    def _destroyed(self, event):
        if event.widget is self:
            self.close()

    @staticmethod
    def _text(widget, text):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    def reset(self, status="Ricerca del contenuto in attesa…", allow_retry=True):
        self.stop()
        self.result = None
        self.status.set(status)
        self.retry_button.configure(state="normal" if allow_retry else "disabled")
        for button in (self.audio_button, self.wav_button, self.text_button, self.video_button, self.gif_button):
            button.configure(state="disabled")
        self.transcript_frame.pack_forget()
        self.video_label.pack_forget()
        self.video_label.configure(image="")
        self.video_image = None
        self.video_index = 0
        self._text(self.transcript, "")
        self.canvas.yview_moveto(0)
        self._text(self.notes, "Le misure radio restano memorizzate. Per il contenuto viene acquisita "
                   "una breve nuova porzione di segnale, senza accessi simultanei al ricevitore.")
        self._update_live_buttons()

    def show(self, result):
        self.reset()
        self.result = result
        source = "DEMO" if result.demo else "HACKRF"
        self.status.set(f"{source} · {result.label}")
        notes = ([result.error] if result.error else []) + list(result.notes)
        if result.audio is not None:
            notes += result.audio.notes
            self.audio_button.configure(state="normal")
            self.wav_button.configure(state="normal")
        if result.messages:
            self.transcript_frame.pack(fill="both", expand=True)
            self._text(self.transcript, "\n\n".join(f"[{item.protocol}] {item.source} → {item.destination}\n{item.text}"
                                                    for item in result.messages))
            self.text_button.configure(state="normal")
        if result.video is not None and result.video.frames:
            notes += result.video.notes
            self.video_label.pack(fill="both", expand=True)
            self.video_button.configure(state="normal")
            self.gif_button.configure(state="normal")
            self._render_frame(0)
        if result.captured_at:
            notes.insert(0, f"Anteprima: {result.duration_s:.2f} s · acquisita {result.captured_at} (UTC)")
        self._text(self.notes, "\n".join(dict.fromkeys(notes)))
        self._update_live_buttons()

    def play_audio(self):
        if not self._live_active() and self.result is not None and self.result.audio is not None:
            self.stop()
            try:
                self.player.play(self.result.audio, volume=self._volume_level())
                self.stop_button.configure(state="normal")
            except (OSError, RuntimeError, ValueError) as exc:
                messagebox.showerror("Riproduzione audio", str(exc), parent=self.winfo_toplevel())

    def stop(self):
        self.player.stop()
        if self.video_timer is not None:
            self.after_cancel(self.video_timer)
            self.video_timer = None
        if self.stop_button.winfo_exists():
            self.stop_button.configure(state="disabled")

    @staticmethod
    def _picture(frame):
        # Decoder rows are individual interlaced fields, not square pixels.
        # Use the same display aspect for the panel and exported animation.
        return Image.fromarray(frame).resize((400, 300))

    def _render_frame(self, index):
        if self.result is None or self.result.video is None:
            return
        frame = self.result.video.frames[index]
        picture = self._picture(frame)
        self.video_image = ImageTk.PhotoImage(picture, master=self)
        self.video_label.configure(image=self.video_image)

    def play_video(self):
        if self._live_active() or self.result is None or self.result.video is None or not self.result.video.frames:
            return
        self.stop()
        self.video_index = 0
        self.stop_button.configure(state="normal")
        self._video_tick()

    def _video_tick(self):
        self.video_timer = None
        video = self.result.video if self.result is not None else None
        if video is None or self.video_index >= len(video.frames):
            return
        self._render_frame(self.video_index)
        self.video_index += 1
        if self.video_index < len(video.frames):
            self.video_timer = self.after(max(10, int(1000 / video.frame_rate)), self._video_tick)
        else:
            self.stop_button.configure(state="disabled")

    def save_audio(self):
        if self.result is None or self.result.audio is None:
            return
        path = filedialog.asksaveasfilename(defaultextension=".wav", initialfile="anteprima_audio.wav",
                                            filetypes=[("Audio WAV", "*.wav")])
        if path:
            try:
                write_wav(path, self.result.audio, volume=1.)
            except (OSError, ValueError) as exc:
                messagebox.showerror("Esportazione audio", str(exc), parent=self.winfo_toplevel())

    def save_text(self):
        if self.result is None or not self.result.messages:
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="messaggi_decodificati.txt",
                                            filetypes=[("Testo", "*.txt")])
        if path:
            try:
                Path(path).write_text(self.transcript.get("1.0", "end-1c") + "\n", encoding="utf-8")
            except OSError as exc:
                messagebox.showerror("Esportazione testo", str(exc), parent=self.winfo_toplevel())

    def save_video(self):
        if self.result is None or self.result.video is None or not self.result.video.frames:
            return
        path = filedialog.asksaveasfilename(defaultextension=".gif", initialfile="anteprima_video.gif",
                                            filetypes=[("Anteprima animata GIF", "*.gif")])
        if path:
            try:
                images = [self._picture(frame) for frame in self.result.video.frames]
                # GIF stores centiseconds. Round cumulative times rather than
                # truncating every 59.94 Hz field to 10 ms and speeding it up.
                rate = self.result.video.frame_rate
                durations = [max(10, 10 * (round((index + 1) * 100 / rate) - round(index * 100 / rate)))
                             for index in range(len(images))]
                images[0].save(path, save_all=True, append_images=images[1:],
                               duration=durations, loop=0)
            except (OSError, ValueError) as exc:
                messagebox.showerror("Esportazione video", str(exc), parent=self.winfo_toplevel())

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.volume.trace_remove("write", self._volume_trace)
        self.stop()
        self.player.close()
