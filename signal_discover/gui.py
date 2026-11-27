from __future__ import annotations

import math
import queue
import threading
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime, timezone
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import backend
from .analysis import analyze
from .discovery import ClassifiedSignal, DiscoveryResult, discover
from .content import ContentResult, inspect_content
from .content_view import ContentPanel
from . import digital_broadcast
from .digital_view import DigitalPanel
from .live_audio import run_live
from .radio_analysis import analysis_capture_config, analyze_with_gain_retry
from .models import Candidate, CaptureConfig, ScanConfig, ScanResult
from .reports import export_analysis, export_csv
from .settings import DEFAULT_PATH, equivalent_setting, load_settings, patch_settings
from .scan_bands import BANDS


BG = "#101827"
PANEL = "#172337"
FIELD = "#213149"
TEXT = "#e7edf7"
MUTED = "#9cacc3"
ACCENT = "#48d7c3"
GOLD = "#ffc66e"


def compact_spectrum(frequencies, powers, limit=5000):
    """Keep max-hold peaks visible when plotting a large sweep."""
    frequencies = np.asarray(frequencies)
    powers = np.asarray(powers)
    if len(frequencies) <= limit:
        return frequencies, powers
    size = math.ceil(len(frequencies) / limit)
    pad = (-len(powers)) % size
    grouped = np.pad(powers, (0, pad), constant_values=-np.inf).reshape(-1, size)
    positions = np.arange(len(grouped)) * size + np.argmax(grouped, axis=1)
    return frequencies[positions], powers[positions]


class Application(tk.Tk):
    def __init__(self, demo=False, settings_path=None):
        super().__init__()
        self.settings_path = DEFAULT_PATH if settings_path is None else settings_path
        self.saved_settings, settings_warning = load_settings(self.settings_path)
        self.title("Signal Discover · HackRF One")
        self.geometry(f"{min(1340, self.winfo_screenwidth() - 60)}x{min(900, self.winfo_screenheight() - 90)}")
        self.minsize(1080, 720)
        self.configure(bg=BG)
        self.events = queue.Queue()
        self.stop_event = threading.Event()
        self.worker = None
        self.busy = None
        self.closing = False
        self.result = None
        self.discovery_result = None
        self.discovery_attempted = 0
        self.discovery_total = 0
        self.discovery_rejected = 0
        self.analysis_result = None
        self.analysis_record = None
        self.analysis_demo = False
        self.last_scan_config = None
        self.last_capture_config = None
        self.analysis_scan_config = None
        self.table_records = {}
        self.content_requests = queue.Queue()
        self.content_cache = OrderedDict()
        self.content_key = None
        self.live_lock = threading.Lock()
        self.live_request = None
        self.live_stop_event = threading.Event()
        self.live_token = 0
        self.live_key = None
        self.live_state = "idle"
        self.live_volume = .25
        self.live_stats = None
        self.radio_metadata = {}
        self.digital_frames = queue.Queue(maxsize=1)
        self.digital_volume = .25
        self.demo = tk.BooleanVar(value=demo)
        self.status = tk.StringVar(value="Pronto. Avvia una scansione oppure attiva la demo.")
        self.source_text = tk.StringVar()
        self.signal_count = tk.StringVar(value="—")
        self.pass_count = tk.StringVar(value="—")
        self.analysis_count = tk.StringVar(value="—")
        self.filter_summary = tk.StringVar(value="L’elenco mostrerà solo i segnali con una famiglia di modulazione stimata.")
        self.inputs = {}
        self._style()
        self._build()
        for key, value in self.saved_settings.items():
            if key in self.inputs:
                self.inputs[key].set(str(value))
        for key in ("start_mhz", "end_mhz"):
            self.inputs[key].trace_add("write", self._sync_band)
        self._sync_band()
        self.tools_label.configure(text=self.inputs["tools_dir"].get() or "Ricerca nel PATH")
        if settings_warning:
            self.status.set(settings_warning)
        self._mode_changed()
        self.protocol("WM_DELETE_WINDOW", self._close)
        self.poll_id = self.after(60, self._poll)

    def _style(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(".", background=PANEL, foreground=TEXT, bordercolor=PANEL, font=("Segoe UI", 10),
                        lightcolor=PANEL, darkcolor=PANEL, troughcolor=BG)
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=PANEL, foreground=TEXT)
        style.configure("Muted.TLabel", foreground=MUTED)
        style.configure("Title.TLabel", background=BG, font=("Segoe UI", 24, "bold"))
        style.configure("Subtitle.TLabel", background=BG, foreground=MUTED)
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Metric.TLabel", font=("Segoe UI", 23, "bold"), foreground=ACCENT)
        style.configure("TButton", background=FIELD, padding=(12, 8), borderwidth=0)
        style.map("TButton", background=[("active", "#304664"), ("disabled", PANEL)],
                  foreground=[("disabled", "#607089")])
        style.configure("Accent.TButton", background=ACCENT, foreground=BG,
                        font=("Segoe UI", 10, "bold"))
        style.map("Accent.TButton", background=[("active", "#7be6d7"), ("disabled", FIELD)],
                  foreground=[("disabled", MUTED)])
        style.configure("TEntry", fieldbackground=FIELD, insertcolor=TEXT, padding=5)
        style.configure("TSpinbox", fieldbackground=FIELD, arrowcolor=TEXT, padding=4)
        style.configure("TCombobox", fieldbackground=FIELD, arrowcolor=TEXT, padding=4)
        style.map("TCombobox", fieldbackground=[("readonly", FIELD)],
                  foreground=[("readonly", TEXT)], selectbackground=[("readonly", FIELD)])
        self.option_add("*TCombobox*Listbox.background", FIELD)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT)
        style.map("TCheckbutton", background=[("active", PANEL)])
        style.configure("Treeview", background=PANEL, fieldbackground=PANEL,
                        foreground=TEXT, rowheight=26, borderwidth=0)
        style.configure("Treeview.Heading", background=FIELD, foreground=MUTED, padding=7)
        style.map("Treeview", background=[("selected", "#24555b")],
                  foreground=[("selected", "#ffffff")])
        style.configure("TNotebook", background=BG, borderwidth=0)
        style.configure("TNotebook.Tab", background=FIELD, padding=(18, 10))
        style.map("TNotebook.Tab", background=[("selected", PANEL)],
                  foreground=[("selected", ACCENT)])
        style.configure("Horizontal.TProgressbar", background=ACCENT, borderwidth=0)
        style.configure("Horizontal.TScale", background=ACCENT, troughcolor=FIELD,
                        bordercolor=FIELD, lightcolor=ACCENT, darkcolor=ACCENT)

    def _build(self):
        header = ttk.Frame(self, padding=(22, 16, 22, 12))
        header.pack(fill="x")
        brand = ttk.Frame(header)
        brand.pack(side="left")
        ttk.Label(brand, text="SIGNAL DISCOVER", style="Title.TLabel").pack(anchor="w")
        ttk.Label(brand, text="Esplora lo spettro  /  HackRF One  /  Solo ricezione",
                  style="Subtitle.TLabel").pack(anchor="w", pady=(3, 0))
        self.scan_button = ttk.Button(header, text="Scansiona e analizza", style="Accent.TButton",
                                      command=self.start_scan)
        self.scan_button.pack(side="right", padx=(8, 0))
        self.stop_button = ttk.Button(header, text="Interrompi", command=self.stop, state="disabled")
        self.stop_button.pack(side="right")
        body = ttk.Frame(self, padding=(20, 0, 20, 0))
        body.pack(fill="both", expand=True)
        sidebar_shell = ttk.Frame(body, style="Panel.TFrame", width=286)
        sidebar_shell.pack(side="left", fill="y", padx=(0, 16))
        sidebar_shell.pack_propagate(False)
        settings_canvas = tk.Canvas(sidebar_shell, bg=PANEL, width=270, highlightthickness=0)
        settings_scroll = ttk.Scrollbar(sidebar_shell, orient="vertical", command=settings_canvas.yview)
        settings_scroll.pack(side="right", fill="y")
        settings_canvas.pack(side="left", fill="both", expand=True)
        settings_canvas.configure(yscrollcommand=settings_scroll.set)
        sidebar = ttk.Frame(settings_canvas, style="Panel.TFrame", padding=14)
        settings_window = settings_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sidebar.bind("<Configure>", lambda _event: settings_canvas.configure(scrollregion=settings_canvas.bbox("all")))
        settings_canvas.bind("<Configure>", lambda event: settings_canvas.itemconfigure(settings_window, width=event.width))
        self._settings(sidebar)

        def scroll_settings(event):
            settings_canvas.yview_scroll(-1 if event.delta > 0 else 1, "units")
            return "break"

        def bind_wheel(widget):
            widget.bind("<MouseWheel>", scroll_settings)
            for child in widget.winfo_children():
                bind_wheel(child)
        bind_wheel(sidebar)
        content = ttk.Frame(body)
        content.pack(side="left", fill="both", expand=True)
        metrics = ttk.Frame(content)
        metrics.pack(fill="x", pady=(0, 12))
        for index, (label, var) in enumerate((("MODULAZIONI STIMATE", self.signal_count),
                                             ("ANALIZZATE / CANDIDATE", self.analysis_count),
                                             ("PASSATE COMPLETE", self.pass_count))):
            card = ttk.Frame(metrics, style="Panel.TFrame", padding=(16, 10))
            card.grid(row=0, column=index, sticky="nsew", padx=(0, 8 if index < 2 else 0))
            metrics.columnconfigure(index, weight=1)
            ttk.Label(card, text=label, style="Muted.TLabel", font=("Segoe UI", 9)).pack(anchor="w")
            ttk.Label(card, textvariable=var, style="Metric.TLabel").pack(anchor="w", pady=(3, 0))
        self.notebook = ttk.Notebook(content)
        self.notebook.pack(fill="both", expand=True)
        self.overview = ttk.Frame(self.notebook, style="Panel.TFrame", padding=10)
        self.detail = ttk.Frame(self.notebook, style="Panel.TFrame", padding=10)
        self.notebook.add(self.overview, text="01  Panoramica spettro")
        self.notebook.add(self.detail, text="02  Analisi frequenza")
        self._overview()
        self._detail()
        self.digital_panel = DigitalPanel(self.notebook, self._search_digital,
            self._receive_digital, self.stop, self._digital_volume_changed)
        self.notebook.add(self.digital_panel, text="03  Radio e TV digitali")
        footer = ttk.Frame(self, padding=(20, 10, 20, 10))
        footer.pack(side="bottom", fill="x", before=body)
        self.progress = ttk.Progressbar(footer, maximum=100, length=170)
        self.progress.pack(side="right", padx=(12, 0))
        ttk.Label(footer, textvariable=self.status, style="Subtitle.TLabel", wraplength=960).pack(side="left")

    def _field(self, parent, label, key, value, values=None, width=10):
        row = ttk.Frame(parent, style="Panel.TFrame")
        row.pack(fill="x", pady=3)
        ttk.Label(row, text=label, style="Muted.TLabel").pack(side="left")
        var = tk.StringVar(value=str(value))
        self.inputs[key] = var
        if values:
            entry = ttk.Combobox(row, textvariable=var, values=values, width=width, state="readonly")
        else:
            entry = ttk.Entry(row, textvariable=var, width=width)
        entry.pack(side="right")
        return entry

    def _settings(self, parent):
        ttk.Label(parent, text="SORGENTE", style="Section.TLabel").pack(anchor="w")
        self.mode_toggle = ttk.Checkbutton(parent, text="Modalità demo (sintetica)", variable=self.demo,
                                           command=self._mode_changed)
        self.mode_toggle.pack(anchor="w", pady=(8, 3))
        ttk.Label(parent, textvariable=self.source_text, foreground=GOLD, wraplength=230).pack(anchor="w")
        self.check_button = ttk.Button(parent, text="Verifica HackRF", command=self.check_device)
        self.check_button.pack(fill="x", pady=6)
        self.inputs["tools_dir"] = tk.StringVar()
        self.path_button = ttk.Button(parent, text="Cartella strumenti HackRF…", command=self._choose_tools)
        self.path_button.pack(fill="x")
        self.tools_label = ttk.Label(parent, text="Ricerca nel PATH", style="Muted.TLabel", wraplength=230)
        self.tools_label.pack(anchor="w", pady=(4, 0))
        ttk.Label(parent, text="Seriale HackRF (vuoto: primo dispositivo)", style="Muted.TLabel",
                  font=("Segoe UI", 9)).pack(anchor="w", pady=(8, 2))
        self.inputs["serial"] = tk.StringVar()
        self.serial_entry = ttk.Entry(parent, textvariable=self.inputs["serial"], width=32)
        self.serial_entry.pack(fill="x")
        ttk.Separator(parent).pack(fill="x", pady=10)
        ttk.Label(parent, text="SCANSIONE", style="Section.TLabel").pack(anchor="w")
        self.band_selector = ttk.Combobox(parent, state="readonly", values=tuple(band.name for band in BANDS))
        self.band_selector.current(0)
        self.band_selector.pack(fill="x", pady=7)
        self.band_selector.bind("<<ComboboxSelected>>", lambda _e: self._preset(self.band_selector.current()))
        self.band_note = tk.StringVar(value=BANDS[0].description)
        ttk.Label(parent, textvariable=self.band_note, style="Muted.TLabel", wraplength=230,
                  font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 7))
        self._field(parent, "Da (MHz)", "start_mhz", 1)
        self._field(parent, "A (MHz)", "end_mhz", 6000)
        self._field(parent, "Bin FFT (kHz)", "bin_khz", 100, ("2.5", "3", "5", "10", "25", "50", "100", "250", "500", "1000"))
        self._field(parent, "Passate", "sweeps", 3)
        self._field(parent, "Soglia (dB)", "threshold_db", 10)
        self._field(parent, "Presenze minime", "min_hits", 1)
        ttk.Label(parent, text="Bin piccoli: più dettaglio e più dati.\nLa potenza è relativa, non in dBm.",
                  style="Muted.TLabel", wraplength=230, font=("Segoe UI", 9)).pack(anchor="w", pady=5)
        ttk.Separator(parent).pack(fill="x", pady=8)
        ttk.Label(parent, text="RICEVITORE E ANALISI", style="Section.TLabel").pack(anchor="w")
        self._field(parent, "LNA (dB)", "lna_gain", 16, tuple(range(0, 41, 8)))
        self._field(parent, "VGA (dB)", "vga_gain", 20, tuple(range(0, 63, 2)))
        self._field(parent, "Campioni (MS/s)", "sample_rate", 8, ("8", "10", "12.5", "16", "20"))
        self._field(parent, "Durata IQ (s)", "duration_s", 0.25, ("0.1", "0.25", "0.5", "1", "2"))
        ttk.Label(parent, text="Amplificatore RF e bias antenna spenti.", style="Muted.TLabel",
                  wraplength=230, font=("Segoe UI", 9)).pack(anchor="w", pady=(6, 0))
        self.save_settings_button = ttk.Button(parent, text="Salva impostazioni", command=self._save_preferences)
        self.save_settings_button.pack(fill="x", pady=(8, 0))

    def _overview(self):
        bar = ttk.Frame(self.overview, style="Panel.TFrame")
        bar.pack(fill="x")
        ttk.Label(bar, text="Segnali con modulazione stimata", style="Section.TLabel").pack(side="left")
        self.export_button = ttk.Button(bar, text="Esporta elenco CSV", command=self.save_csv, state="disabled")
        self.export_button.pack(side="right")
        self.spectrum_toggle = ttk.Button(bar, text="Mostra spettro", command=self._toggle_spectrum)
        self.spectrum_toggle.pack(side="right", padx=8)
        self.spectrum_panel = ttk.Frame(self.overview, style="Panel.TFrame", height=170)
        self.spectrum_panel.pack_propagate(False)
        self.spectrum_visible = False
        self.spectrum_figure = Figure(figsize=(8, 1.25), dpi=100, facecolor=PANEL)
        self.spectrum_ax = self.spectrum_figure.add_subplot(111)
        self._format_axis(self.spectrum_ax, "Frequenza (MHz)", "Livello (dB)")
        self.spectrum_ax.text(.5, .5, "Avvia una scansione per esplorare lo spettro", color=MUTED,
                              ha="center", va="center", transform=self.spectrum_ax.transAxes)
        self.spectrum_figure.tight_layout(pad=.8)
        self.spectrum_canvas = FigureCanvasTkAgg(self.spectrum_figure, master=self.spectrum_panel)
        self.toolbar = NavigationToolbar2Tk(self.spectrum_canvas, self.spectrum_panel, pack_toolbar=False)
        self.toolbar.configure(background=PANEL)
        for child in self.toolbar.winfo_children():
            try:
                child.configure(background=PANEL, foreground=MUTED)
            except tk.TclError:
                pass
        self.toolbar.pack(side="bottom", fill="x")
        self.spectrum_canvas.get_tk_widget().pack(fill="both", expand=True)
        self.table_panel = ttk.Frame(self.overview, style="Panel.TFrame")
        self.table_panel.pack(fill="both", expand=True)
        ttk.Label(self.table_panel, textvariable=self.filter_summary, style="Muted.TLabel",
                  wraplength=900).pack(anchor="w", pady=(5, 3))
        ttk.Label(self.table_panel, text="Clicca per misure e ricerca di audio, testo o video. Le acquisizioni restano in sequenza.",
                  style="Muted.TLabel", font=("Segoe UI", 9)).pack(anchor="w", pady=(0, 5))
        table_frame = ttk.Frame(self.table_panel, style="Panel.TFrame")
        table_frame.pack(fill="both", expand=True)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        columns = ("frequency", "modulation", "confidence", "bandwidth", "power", "snr", "hits")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", height=18, selectmode="browse")
        for name, label, width in zip(columns, ("Frequenza · MHz", "Modulazione", "Confidenza", "Banda · kHz",
                                                 "dB rel.", "SNR IQ · dB", "Presenze"), (145, 150, 100, 110, 85, 105, 85)):
            self.table.heading(name, text=label, command=lambda key=name: self._sort_table(key))
            self.table.column(name, width=width, minwidth=width - 15,
                              anchor="w" if name in ("modulation", "confidence") else "e")
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        horizontal = ttk.Scrollbar(table_frame, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=scrollbar.set, xscrollcommand=horizontal.set)
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.table.bind("<<TreeviewSelect>>", self._select_candidate)

    def _toggle_spectrum(self):
        if self.spectrum_visible:
            self.spectrum_panel.pack_forget()
        else:
            self.spectrum_panel.pack(fill="x", pady=(4, 0), before=self.table_panel)
        self.spectrum_visible = not self.spectrum_visible
        self.spectrum_toggle.configure(text="Nascondi spettro" if self.spectrum_visible else "Mostra spettro")

    def _detail(self):
        manual = ttk.Frame(self.detail, style="Panel.TFrame")
        manual.pack(fill="x", pady=(0, 8))
        ttk.Label(manual, text="Frequenza (MHz)", style="Muted.TLabel").pack(side="left")
        self.manual_frequency = tk.StringVar(value="100.1")
        ttk.Entry(manual, textvariable=self.manual_frequency, width=12).pack(side="left", padx=6)
        ttk.Label(manual, text="Banda indicativa (kHz)", style="Muted.TLabel").pack(side="left", padx=(8, 0))
        self.manual_bandwidth = tk.StringVar(value="200")
        ttk.Entry(manual, textvariable=self.manual_bandwidth, width=8).pack(side="left", padx=6)
        self.analyze_button = ttk.Button(manual, text="Analizza", style="Accent.TButton", command=self.analyze_manual)
        self.analyze_button.pack(side="left", padx=6)
        self.json_button = ttk.Button(manual, text="Report JSON", command=self.save_json, state="disabled")
        self.json_button.pack(side="right")
        self.detail_title = tk.StringVar(value="Seleziona una frequenza dalla panoramica")
        ttk.Label(self.detail, textvariable=self.detail_title, style="Section.TLabel").pack(anchor="w", pady=5)
        self.detail_tabs = ttk.Notebook(self.detail)
        self.detail_tabs.pack(fill="both", expand=True)
        self.content_panel = ContentPanel(self.detail_tabs, self._retry_content,
                                          self._start_live, self._stop_live, self._set_live_volume)
        self.measurements = ttk.Frame(self.detail_tabs, style="Panel.TFrame")
        self.detail_tabs.add(self.content_panel, text="Contenuto")
        self.detail_tabs.add(self.measurements, text="Misure e grafici")
        text_frame = ttk.Frame(self.measurements, style="Panel.TFrame")
        text_frame.pack(fill="x", pady=(3, 8))
        self.detail_text = tk.Text(text_frame, height=8, wrap="word", bg=FIELD, fg=TEXT,
                                   relief="flat", padx=12, pady=10, font=("Segoe UI", 10),
                                   insertbackground=TEXT, state="disabled")
        text_scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.detail_text.yview)
        self.detail_text.configure(yscrollcommand=text_scroll.set)
        text_scroll.pack(side="right", fill="y")
        self.detail_text.pack(side="left", fill="x", expand=True)
        self._set_detail_text("L’analisi mostra spettro, inviluppo, frequenza istantanea e diagramma IQ.\n\n"
                              "La modulazione è una stima euristica. La cifratura richiede evidenze di protocollo: "
                              "un segnale digitale o simile a rumore non dimostra che sia criptato.")
        self.analysis_figure = Figure(figsize=(8, 4), dpi=100, facecolor=PANEL)
        self.analysis_axes = self.analysis_figure.subplots(2, 2)
        for ax in self.analysis_axes.flat:
            self._format_axis(ax, "", "")
        self.analysis_figure.tight_layout(pad=2)
        self.analysis_canvas = FigureCanvasTkAgg(self.analysis_figure, master=self.measurements)
        self.analysis_canvas.get_tk_widget().pack(fill="both", expand=True)

    @staticmethod
    def _format_axis(ax, xlabel, ylabel):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=MUTED, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#35465e")
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.title.set_color(TEXT)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=.12, color=MUTED)

    def _set_detail_text(self, text):
        self.detail_text.configure(state="normal")
        self.detail_text.delete("1.0", "end")
        self.detail_text.insert("1.0", text)
        self.detail_text.configure(state="disabled")

    def _mode_changed(self):
        self.source_text.set("DEMO · segnali generati, nessuna misura RF" if self.demo.get()
                             else "HARDWARE · ricezione reale")

    def _choose_tools(self):
        path = filedialog.askdirectory(title="Cartella contenente hackrf_sweep e hackrf_transfer")
        if path:
            self.inputs["tools_dir"].set(path)
            self.tools_label.configure(text=path)
            self._save_preferences(keys=("tools_dir",), force_keys=("tools_dir",))

    def _save_preferences(self, keys=None, force_keys=()):
        values = {key: var.get() for key, var in self.inputs.items()}
        unchanged = {key for key, value in values.items()
                     if equivalent_setting(key, value, self.saved_settings.get(key))}
        try:
            merged = patch_settings(values, self.saved_settings, self.settings_path, keys, force_keys)
        except (OSError, ValueError) as exc:
            messagebox.showwarning("Impostazioni non salvate", str(exc), parent=self)
            return False
        selected = set(values) if keys is None else set(keys)
        for key in unchanged | selected:
            if key in self.inputs and key in merged:
                self.inputs[key].set(str(merged[key]))
        self.saved_settings = merged
        self.tools_label.configure(text=self.inputs["tools_dir"].get() or "Ricerca nel PATH")
        self.status.set("Impostazioni salvate per il prossimo avvio.")
        return True

    def _preset(self, index):
        if not 0 <= index < len(BANDS):
            return
        band = BANDS[index]
        self.inputs["start_mhz"].set(f"{band.start_mhz:g}")
        self.inputs["end_mhz"].set(f"{band.end_mhz:g}")
        self.inputs["bin_khz"].set(f"{band.bin_khz:g}")
        self._sync_band()

    def _sync_band(self, *_args):
        try:
            start, end = (float(self.inputs[key].get()) for key in ("start_mhz", "end_mhz"))
        except ValueError:
            start = end = math.nan
        for index, band in enumerate(BANDS):
            if math.isclose(start, band.start_mhz, abs_tol=1e-9) and math.isclose(end, band.end_mhz, abs_tol=1e-9):
                self.band_selector.current(index)
                self.band_note.set(band.description)
                return
        self.band_selector.set("Intervallo personalizzato")
        self.band_note.set("Frequenze in MHz, anche decimali (es. 1.6065). Campo supportato: 1–6000 MHz.")

    def _scan_config(self):
        values = self.inputs
        cfg = ScanConfig(start_mhz=float(values["start_mhz"].get()), end_mhz=float(values["end_mhz"].get()),
                         bin_width_hz=int(float(values["bin_khz"].get()) * 1000),
                         sweeps=int(values["sweeps"].get()), threshold_db=float(values["threshold_db"].get()),
                         min_hits=int(values["min_hits"].get()), lna_gain=int(values["lna_gain"].get()),
                         vga_gain=int(values["vga_gain"].get()), tools_dir=values["tools_dir"].get(),
                         serial=values["serial"].get().strip(), demo=self.demo.get())
        cfg.validate()
        return cfg

    def _launch(self, kind, task):
        if self.busy:
            return
        self.busy = kind
        self.stop_event = threading.Event()
        self._busy_controls(True)

        def run():
            try:
                result = task(self.stop_event)
                self.events.put((kind, result))
            except Exception as exc:
                self.events.put(("error", str(exc)))
            finally:
                self.events.put(("finished", kind))
        self.worker = threading.Thread(target=run, daemon=True, name="signal-discover-" + kind)
        self.worker.start()

    def _busy_controls(self, busy):
        state = "disabled" if busy else "normal"
        for widget in (self.scan_button, self.analyze_button, self.check_button, self.mode_toggle,
                       self.path_button, self.serial_entry, self.save_settings_button):
            widget.configure(state=state)
        self.stop_button.configure(state="normal" if busy else "disabled")
        self.digital_panel.set_busy(busy, self.busy in ("digital_search", "digital_receive"))

    def _digital_volume_changed(self, volume):
        self.digital_volume = max(0., min(1., volume))

    def _digital_frame(self, frame):
        # Latest frame wins; long reception must not grow the Tk event queue.
        try:
            self.digital_frames.get_nowait()
        except queue.Empty:
            pass
        try:
            self.digital_frames.put_nowait(frame)
        except queue.Full:
            pass

    def _prepare_digital(self):
        self.content_panel.stop()
        self._discard_content_requests()
        self._stop_live()
        self.digital_panel.clear_video()
        while not self.digital_frames.empty():
            try:
                self.digital_frames.get_nowait()
            except queue.Empty:
                break
        self.notebook.select(self.digital_panel)

    def _search_digital(self, profile):
        if self.busy:
            return
        try:
            config = self._capture_config(192352000., 1536000., self.demo.get())
        except ValueError as exc:
            messagebox.showerror("Ricezione digitale", str(exc), parent=self)
            return
        self._prepare_digital()
        self.digital_panel.clear()
        self.digital_panel.status.set("Ricerca multiplex e lettura dei programmi trasmessi…")
        self.status.set("Ricerca digitale in corso · Ferma per interrompere.")
        self.progress["value"] = 0
        self._launch("digital_search", lambda stop: digital_broadcast.search(profile, config, stop,
            lambda row: self.events.put(("digital_result", row))))

    def _receive_digital(self, result, service):
        if self.busy:
            return
        if self.demo.get() != result.get("demo", False):
            self.digital_panel.status.set("La modalità è cambiata: ripeti la ricerca prima di avviare la ricezione.")
            return
        try:
            config = self._capture_config(result["frequency_hz"], 1536000., result.get("demo", False))
        except ValueError as exc:
            messagebox.showerror("Ricezione digitale", str(exc), parent=self)
            return
        self._prepare_digital()
        self.digital_panel.status.set(f"Sintonizzazione di {service.get('label') or service['id']}…")
        self.status.set("Ricezione digitale in avvio…")
        self._launch("digital_receive", lambda stop: digital_broadcast.receive(result, service, config, stop,
            lambda update: self.events.put(("digital_update", update)), self._digital_frame,
            lambda: self.digital_volume))

    def start_scan(self):
        if self.busy:
            return
        if not self._save_preferences():
            return
        try:
            config = self._scan_config()
            capture_template = self._capture_config(config.start_mhz * 1e6, config.bin_width_hz, config.demo)
        except ValueError as exc:
            messagebox.showerror("Parametri scansione", str(exc), parent=self)
            return
        self.last_scan_config = config
        self.result = None
        self.discovery_result = None
        self.discovery_attempted = self.discovery_total = self.discovery_rejected = 0
        self.table.delete(*self.table.get_children())
        self.table_records.clear()
        self.content_cache.clear()
        self.radio_metadata = {}
        self.content_panel.clear_radio_metadata()
        self._discard_content_requests()
        self.content_key = None
        self.content_panel.set_live_available(False)
        self.content_panel.reset("Seleziona una frequenza dopo la classificazione.", allow_retry=False)
        self.signal_count.set("0")
        self.pass_count.set(f"0 / {config.sweeps}")
        self.analysis_count.set("0 / —")
        self.filter_summary.set("Ricerca delle frequenze candidate; seguirà l’analisi automatica della modulazione.")
        self.analysis_result = self.analysis_record = None
        self.json_button.configure(state="disabled")
        self.detail_title.set("Seleziona una frequenza dalla panoramica")
        self._set_detail_text("La tabella mostrerà solo analisi con una famiglia di modulazione stimata.\n"
                              "Il clic aprirà le misure memorizzate e cercherà contenuti in una breve nuova acquisizione.")
        for ax in self.analysis_axes.flat:
            ax.clear()
            self._format_axis(ax, "", "")
        self.analysis_canvas.draw_idle()
        self.progress["value"] = 0
        self.export_button.configure(state="disabled")
        self.notebook.select(self.overview)
        self.status.set("Scansione in avvio…")
        self.spectrum_ax.clear()
        self._format_axis(self.spectrum_ax, "Frequenza (MHz)", "Livello (dB)")
        self.spectrum_canvas.draw_idle()
        self._launch("discovery", lambda stop: discover(
            config, capture_template, stop, lambda update: self.events.put(("discovery_update", update)),
            service_requests=self._service_radio))

    def stop(self):
        self.content_panel.stop()
        self._stop_live()
        if self.busy:
            self.stop_event.set()
            self.status.set("Interruzione in corso…")

    def check_device(self):
        if self.busy:
            return
        if not self._save_preferences(keys=("tools_dir", "serial")):
            return
        tools_dir = self.inputs["tools_dir"].get()
        serial = self.inputs["serial"].get().strip()
        self.status.set("Verifica del ricevitore…")
        self._launch("device", lambda _stop: backend.check_device(tools_dir, serial))

    def _select_candidate(self, _event=None):
        selection = self.table.selection()
        if not selection:
            return
        record = self.table_records.get(selection[0])
        if record is None or self.busy not in (None, "discovery", "content", "radio"):
            return
        if self.live_key is not None and self.live_key != id(record):
            self._stop_live()
        self.analysis_record = record
        self.last_capture_config = record.capture_config
        self.analysis_scan_config = self.last_scan_config
        self.analysis_demo = record.capture_config.demo
        self.manual_frequency.set(f"{record.analysis.frequency_hz / 1e6:.6f}")
        self.manual_bandwidth.set(f"{record.capture_config.bandwidth_hint_hz / 1000:.1f}")
        self.detail_title.set(f"{record.analysis.frequency_hz / 1e6:.6f} MHz · "
                              f"{'DEMO' if self.analysis_demo else 'HACKRF'} · misure RF memorizzate")
        self.notebook.select(self.detail)
        self._show_analysis(record.analysis)
        self._update_live_available()
        self.detail_tabs.select(self.content_panel)
        self._request_content(record)

    def _discard_content_requests(self):
        try:
            while True:
                self.content_requests.get_nowait()
        except queue.Empty:
            pass

    def _request_content(self, record, force=False):
        key = id(record)
        if key != self.content_key:
            self.radio_metadata = {}
            self.content_panel.clear_radio_metadata()
        self.content_key = key
        self._discard_content_requests()
        if key in self.content_cache and not force:
            self.content_cache.move_to_end(key)
            self.content_panel.show(self.content_cache[key][1])
            return
        self.content_panel.reset("Ricerca del contenuto in attesa della prossima acquisizione libera…")
        self.content_requests.put((key, record))
        if not self.busy:
            self._launch("content", self._service_radio)

    def _retry_content(self):
        if self.analysis_record is not None and self.busy in (None, "content", "discovery", "radio"):
            self._request_content(self.analysis_record, force=True)

    def _set_live_volume(self, value):
        self.live_volume = max(0., min(1., float(value)))

    def _live_mode(self):
        record = self.analysis_record
        if record is None:
            return None
        frequency = record.analysis.frequency_hz
        family = record.modulation_family
        if 87.5e6 <= frequency <= 108e6:
            return "FM", 200_000., "FM larga" + (" · tentativo manuale" if family != "FM" else "")
        if family == "AM":
            return "AM", max(12_500., record.capture_config.bandwidth_hint_hz), "AM"
        if family == "FM":
            bandwidth = max(12_500., record.capture_config.bandwidth_hint_hz)
            return "FM", bandwidth, "FM larga" if bandwidth >= 80_000 else "FM stretta"
        return None

    def _update_live_available(self):
        mode = self._live_mode()
        self.content_panel.set_live_available(mode is not None, mode[2] if mode else "")

    def _start_live(self):
        mode = self._live_mode()
        if mode is None or self.live_state in ("pending", "playing", "stopping"):
            return
        if self.busy not in (None, "discovery", "content", "radio"):
            self.content_panel.set_live_state("idle", "Attendi la fine dell’analisi.")
            return
        record = self.analysis_record
        family, bandwidth, description = mode
        config = replace(record.capture_config, frequency_hz=record.analysis.frequency_hz,
                         sample_rate=8_000_000, bandwidth_hint_hz=bandwidth)
        self.content_panel.stop()
        self.radio_metadata = {}
        self.content_panel.clear_radio_metadata()
        self._discard_content_requests()
        self.live_token += 1
        self.live_key = id(record)
        self.live_stop_event = threading.Event()
        with self.live_lock:
            self.live_request = (self.live_token, config, family, self.live_stop_event)
        self.live_state = "pending"
        self.content_panel.set_live_state("pending", f"Attendo il ricevitore · {config.frequency_hz / 1e6:.6f} MHz · {description}")
        if not self.busy:
            self._launch("radio", self._service_radio)

    def _stop_live(self):
        self.live_stop_event.set()
        if self.live_state in ("pending", "playing"):
            self.live_state = "stopping"
            self.content_panel.set_live_state("stopping", "Arresto ascolto e rilascio del ricevitore…")

    def _service_radio(self, stop):
        """One radio owner: finish a capture, stream until Stop, then resume survey."""
        with self.live_lock:
            request, self.live_request = self.live_request, None
        if request is not None:
            token, config, family, live_stop = request
            stats, error = None, ""
            if not stop.is_set() and not live_stop.is_set():
                try:
                    stats = run_live(config, family, live_stop,
                                     lambda update: self.events.put(("live_update", (token, update))),
                                     lambda: self.live_volume)
                except Exception as exc:
                    # run_live returns normally on Stop. A raised exception,
                    # including cleanup failure, remains an actual error.
                    error = str(exc)
            self.events.put(("live_finished", (token, stats, error)))
        if not stop.is_set():
            self._service_content(stop)

    def _service_content(self, stop):
        """Called only by the single radio worker, between candidate captures."""
        request = None
        try:
            while True:
                request = self.content_requests.get_nowait()
        except queue.Empty:
            pass
        if request is None or stop.is_set():
            return
        key, record = request
        self.events.put(("content_started", key))
        try:
            result = inspect_content(record, stop)
        except Exception as exc:
            result = ContentResult(record.analysis.frequency_hz, record.capture_config.demo, error=str(exc))
        self.events.put(("content_ready", (key, record, result)))

    def analyze_manual(self):
        try:
            frequency = float(self.manual_frequency.get().replace(",", ".")) * 1e6
            bandwidth = float(self.manual_bandwidth.get().replace(",", ".")) * 1000
            self._start_analysis(frequency, bandwidth, self.demo.get())
        except ValueError as exc:
            messagebox.showerror("Parametri analisi", str(exc), parent=self)

    def _capture_config(self, frequency, bandwidth, demo):
        cfg = CaptureConfig(frequency_hz=frequency, bandwidth_hint_hz=bandwidth,
                            sample_rate=int(float(self.inputs["sample_rate"].get()) * 1e6),
                            duration_s=float(self.inputs["duration_s"].get()),
                            lna_gain=int(self.inputs["lna_gain"].get()), vga_gain=int(self.inputs["vga_gain"].get()),
                            tools_dir=self.inputs["tools_dir"].get(),
                            serial=self.inputs["serial"].get().strip(), demo=demo)
        cfg.validate()
        return cfg

    def _start_analysis(self, frequency, bandwidth, demo, scan_config=None):
        if self.busy:
            return
        if not self._save_preferences(keys=("tools_dir", "serial", "lna_gain", "vga_gain",
                                           "sample_rate", "duration_s")):
            return
        try:
            cfg = analysis_capture_config(self._capture_config(frequency, bandwidth, demo))
        except ValueError as exc:
            messagebox.showerror("Parametri analisi", str(exc), parent=self)
            return
        self.last_capture_config = cfg
        self.analysis_scan_config = scan_config
        self.analysis_result = None
        self.analysis_record = None
        self.content_key = None
        self.radio_metadata = {}
        self.content_panel.clear_radio_metadata()
        self.content_panel.set_live_available(False)
        self.content_panel.reset("Attendo la stima della modulazione…", allow_retry=False)
        self.analysis_demo = demo
        self.json_button.configure(state="disabled")
        self.notebook.select(self.detail)
        self.detail_tabs.select(self.content_panel)
        self.detail_title.set(f"{frequency / 1e6:.6f} MHz · {'DEMO SINTETICA' if demo else 'HACKRF / RICEZIONE'}")
        self._set_detail_text("Acquisizione campioni IQ e analisi in corso…")
        for ax in self.analysis_axes.flat:
            ax.clear()
            self._format_axis(ax, "", "")
        self.analysis_canvas.draw_idle()
        self.status.set("Acquisizione dedicata: {:.6f} MHz…".format(frequency / 1e6))
        self.progress["value"] = 0

        def task(stop):
            capture = backend.capture(cfg, stop)
            if stop.is_set():
                return None
            self.events.put(("analysis_status", "Campioni acquisiti. Analisi della modulazione…"))
            result, used_config = analyze_with_gain_retry(capture, cfg, stop, analyze,
                lambda message: self.events.put(("analysis_status", message)))
            return None if stop.is_set() else (result, used_config)
        self._launch("analysis", task)

    def _poll(self):
        try:
            while True:
                kind, payload = self.events.get_nowait()
                if self.closing:
                    if kind == "finished":
                        self.destroy()
                        return
                    continue
                if kind == "discovery_update":
                    self.progress["value"] = max(0, min(100, payload.progress * 100))
                    self.status.set(payload.message)
                    if payload.scan_result is not None:
                        self._show_scan(payload.scan_result)
                    self.discovery_attempted = payload.attempted
                    self.discovery_total = payload.total_candidates
                    self.discovery_rejected = payload.rejected
                    if payload.signal is not None:
                        self._add_classified(payload.signal)
                    self._update_discovery_counts()
                elif kind == "discovery":
                    self.discovery_result = payload
                    self.result = payload.scan
                    self.discovery_attempted = payload.attempted
                    self.discovery_total = payload.total_candidates
                    self.discovery_rejected = payload.rejected
                    self._update_discovery_counts()
                    self.analysis_count.set(f"{payload.attempted} / {payload.total_candidates}")
                    self.export_button.configure(state="normal" if self.table_records else "disabled")
                    prefix = "Interrotta" if payload.cancelled else "Scansione e analisi completate"
                    self.status.set(f"{prefix} · {len(payload.signals)} modulazioni stimate · "
                                    f"{payload.attempted}/{payload.total_candidates} candidate analizzate")
                    if payload.error:
                        self.status.set("Analisi incompleta: " + payload.error)
                        messagebox.showerror("Analisi automatica", payload.error, parent=self)
                    elif not payload.cancelled:
                        self.progress["value"] = 100
                        if not payload.signals:
                            self.filter_summary.set(
                                f"Nessuna modulazione stimata nelle {payload.attempted} frequenze analizzate. "
                                "I risultati non identificati sono esclusi dall’elenco."
                                if payload.total_candidates else
                                "Nessuna frequenza candidata sopra la soglia selezionata.")
                    if payload.errors:
                        self.filter_summary.set(self.filter_summary.get() + f" · {len(payload.errors)} errori di analisi")
                elif kind == "analysis":
                    if payload is not None:
                        payload, self.last_capture_config = payload
                        self._show_analysis(payload)
                        record = ClassifiedSignal(
                            candidate=Candidate(
                                payload.frequency_hz, max(payload.occupied_bandwidth_hz, 1.), 0., 0., payload.snr_db),
                            analysis=payload, capture_config=self.last_capture_config,
                            analyzed_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                        self.analysis_record = record
                        self._update_live_available()
                        self._request_content(record)
                        self.status.set("Analisi completata. La modulazione resta una stima; cifratura non determinabile.")
                        self.progress["value"] = 100
                    else:
                        self._set_detail_text("Analisi interrotta.")
                        self.status.set("Analisi interrotta.")
                elif kind == "analysis_status":
                    self.status.set(payload)
                    self.progress["value"] = 60
                elif kind == "content_started":
                    if payload == self.content_key:
                        self.content_panel.status.set("Acquisizione e ricerca di contenuti decodificabili…")
                elif kind == "content_ready":
                    key, record, result = payload
                    if not result.cancelled:
                        self.content_cache[key] = (record, result)
                        self.content_cache.move_to_end(key)
                        while len(self.content_cache) > 8:
                            self.content_cache.popitem(last=False)
                    if key == self.content_key:
                        self.content_panel.show(result)
                elif kind == "live_update":
                    token, update = payload
                    if token == self.live_token and self.live_state != "stopping":
                        state = update.get("state", "playing")
                        if state in ("starting", "playing"):
                            self.live_state = "pending" if state == "starting" else "playing"
                            self.live_stats = update
                            self._show_radio_metadata(update)
                            self.content_panel.set_live_state(self.live_state, update.get("message", "Ascolto in corso…"))
                            if self.live_state == "playing":
                                self.status.set("Ascolto live · Ferma ascolto per riprendere l’analisi automatica."
                                                if self.busy == "discovery" else "Ascolto live in corso.")
                elif kind == "live_finished":
                    token, stats, error = payload
                    if token == self.live_token:
                        if stats:
                            self._show_radio_metadata(stats)
                        self.live_key = None
                        self.live_stats = stats
                        self.live_state = "error" if error else "idle"
                        self.content_panel.set_live_state(self.live_state,
                            "Ascolto non disponibile: " + error if error else "Ascolto fermato · ricevitore rilasciato")
                        if self.busy != "discovery":
                            self.status.set("Ascolto non disponibile: " + error if error else "Ascolto fermato · ricevitore rilasciato.")
                elif kind == "device":
                    self.status.set("Verifica HackRF completata.")
                    messagebox.showinfo("Ricevitore HackRF", payload, parent=self)
                elif kind == "digital_result":
                    self.digital_panel.update_result(payload)
                    self.progress["value"] = max(0, min(100, payload.get("progress", 0) * 100))
                    self.digital_panel.status.set(f"{payload['channel']} · {payload['message']}")
                elif kind == "digital_search":
                    count = sum(len(row.get("services", ())) for row in payload["results"])
                    errors = sum(bool(row.get("error")) for row in payload["results"])
                    prefix = "Ricerca interrotta" if payload["cancelled"] else "Ricerca completata"
                    message = f"{prefix} · {count} programmi identificati · {len(payload['results'])}/{payload['total']} canali esaminati"
                    if errors:
                        message += f" · {errors} errori (dettaglio nella tabella)"
                    elif payload["results"] and all(row.get("demo") for row in payload["results"]):
                        message += ". DEMO: OFDM sintetico, senza programmi audio/video codificati."
                    elif not count and not payload["cancelled"]:
                        message += ". Nessun programma decodificato: controlla antenna, posizione e guadagni."
                    self.digital_panel.status.set(message)
                    self.status.set(message)
                elif kind == "digital_update":
                    message = payload.get("message", "Ricezione digitale in corso…")
                    self.digital_panel.status.set(message)
                    self.status.set(message)
                    details = payload.get("detail", "")
                    if "ts_bytes" in payload:
                        details += f" · TS {payload['ts_bytes'] / 1e6:.1f} MB · video {payload.get('video_frames', 0)} fotogrammi · audio {payload.get('played_frames', 0) / 48000:.1f} s"
                    if details:
                        self.digital_panel.details.set(details.strip(" ·"))
                elif kind == "digital_receive":
                    message = "Ricezione fermata · HackRF rilasciato."
                    self.digital_panel.status.set(message)
                    self.status.set(message)
                elif kind == "error":
                    if self.busy in ("digital_search", "digital_receive"):
                        self.digital_panel.status.set("Operazione interrotta." if self.stop_event.is_set() else payload)
                    if self.stop_event.is_set():
                        self.status.set("Operazione interrotta.")
                        if self.busy == "analysis":
                            self._set_detail_text("Analisi interrotta.")
                    else:
                        self.status.set("Operazione non completata: " + payload)
                        if self.busy == "analysis":
                            self._set_detail_text("Analisi non completata.\n" + payload)
                        messagebox.showerror("Signal Discover", payload, parent=self)
                elif kind == "finished":
                    self.busy = None
                    self._busy_controls(False)
                    if self.stop_event.is_set():
                        self._discard_content_requests()
                        with self.live_lock:
                            self.live_request = None
                        self.live_key = None
                        self.live_state = "idle"
                        self.content_panel.set_live_state("idle", "Ascolto fermato")
                        if self.content_key is not None and self.content_panel.result is None:
                            self.content_panel.show(ContentResult(
                                self.analysis_record.analysis.frequency_hz,
                                self.analysis_record.capture_config.demo, cancelled=True))
                        elif payload == "analysis" and self.analysis_result is None:
                            self.content_panel.reset("Analisi interrotta.", allow_retry=False)
                    elif self.live_request is not None or not self.content_requests.empty():
                        self._launch("radio", self._service_radio)
        except queue.Empty:
            pass
        if not self.closing:
            try:
                frame = self.digital_frames.get_nowait()
            except queue.Empty:
                pass
            else:
                self.digital_panel.show_frame(frame)
        if self.winfo_exists():
            self.poll_id = self.after(60, self._poll)

    def _show_scan(self, result: ScanResult):
        self.result = result
        self.pass_count.set(f"{result.completed_sweeps} / {result.total_sweeps}")
        ax = self.spectrum_ax
        ax.clear()
        self._format_axis(ax, "Frequenza (MHz)", "Livello (dB)")
        if len(result.frequencies_hz):
            freq, power = compact_spectrum(result.frequencies_hz, result.powers_db)
            ax.plot(freq / 1e6, power, color=ACCENT, linewidth=.7)
            ax.set_xlim(freq[0] / 1e6, freq[-1] / 1e6)
        ax.text(.01, .94, "DEMO · spettro sintetico" if result.demo else "HACKRF · spettro ricevuto",
                transform=ax.transAxes, color=GOLD, fontsize=8, va="top")
        self.spectrum_figure.tight_layout(pad=.8)
        self.spectrum_canvas.draw_idle()

    def _show_radio_metadata(self, update):
        if self.analysis_record is None or id(self.analysis_record) != self.live_key:
            return
        names = ("frequency_hz", "audio_channels", "stereo_locked", "stereo_blend",
                 "pilot_snr_db", "pilot_frequency_hz", "rds")
        self.radio_metadata = {name: update[name] for name in names if name in update}
        self.radio_metadata["source"] = "demo" if update.get("demo", self.analysis_record.capture_config.demo) else "hackrf"
        self.radio_metadata["received_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.content_panel.set_radio_metadata(self.radio_metadata)

    def _add_classified(self, record: ClassifiedSignal):
        if not record.modulation_family:
            return
        iid = str(len(self.table_records))
        self.table_records[iid] = record
        candidate, analysis = record.candidate, record.analysis
        self.table.insert("", "end", iid=iid, values=(f"{analysis.frequency_hz / 1e6:.6f}",
                          record.modulation_family, analysis.confidence, f"{analysis.occupied_bandwidth_hz / 1000:.1f}",
                          f"{candidate.power_db:.1f}", f"{analysis.snr_db:.1f}", str(candidate.hits)))
        self.export_button.configure(state="normal")

    def _update_discovery_counts(self):
        self.signal_count.set(str(len(self.table_records)))
        self.analysis_count.set(f"{self.discovery_attempted} / {self.discovery_total or '—'}")
        if self.discovery_total:
            source = "DEMO" if self.result is not None and self.result.demo else "HACKRF"
            self.filter_summary.set(f"{source} · {len(self.table_records)} mostrate · {self.discovery_attempted}/{self.discovery_total} "
                                    f"analizzate · {self.discovery_rejected} escluse. Modulazioni stimate, non certe.")

    def _show_analysis(self, result):
        self.analysis_result = result
        self.json_button.configure(state="normal")
        text = (f"Modulazione possibile: {result.modulation}  |  Confidenza: {result.confidence} (euristica)\n"
                f"Frequenza stimata: {result.frequency_hz / 1e6:.6f} MHz  |  "
                f"Banda: {result.occupied_bandwidth_hz / 1000:.2f} kHz  |  SNR stimato: {result.snr_db:.1f} dB\n"
                f"Cifratura: {result.encryption_status}. {result.encryption_reason}")
        if result.alternatives:
            text += "\nAlternative: " + "; ".join(result.alternatives)
        if result.notes:
            text += "\n" + "\n".join(result.notes)
        if self.analysis_record is not None:
            text += "\nAcquisizione memorizzata (UTC): " + self.analysis_record.analyzed_at
        self._set_detail_text(text)
        a, b, c, d = self.analysis_axes.flat
        for ax in self.analysis_axes.flat:
            ax.clear()
        self._format_axis(a, "Frequenza (MHz)", "PSD relativa (dB/Hz)")
        a.plot(result.spectrum_frequencies_hz / 1e6, result.spectrum_db, color=ACCENT, linewidth=.7)
        a.set_title("Spettro del canale", fontsize=10, color=TEXT)
        self._format_axis(b, "I", "Q")
        points = result.constellation
        b.scatter(points.real, points.imag, s=2, color=GOLD, alpha=.35)
        b.set_aspect("equal", adjustable="datalim")
        b.set_title("Diagramma IQ · senza sincronizzazione simboli", fontsize=9, color=TEXT)
        self._format_axis(c, "Tempo (ms)", "Ampiezza")
        c.plot(result.time_s * 1000, result.envelope, color=ACCENT, linewidth=.7)
        c.set_title("Inviluppo", fontsize=10, color=TEXT)
        self._format_axis(d, "Tempo (ms)", "Deviazione (kHz)")
        instant = result.instantaneous_frequency_hz
        times = result.time_s[:len(instant)]
        d.plot(times * 1000, instant / 1000, color="#ab9bff", linewidth=.6)
        d.set_title("Frequenza istantanea", fontsize=10, color=TEXT)
        self.analysis_figure.tight_layout(pad=1.6)
        self.analysis_canvas.draw_idle()

    def _sort_table(self, column):
        convert = str.casefold if column in ("modulation", "confidence") else float
        rows = [(convert(self.table.set(item, column)), item) for item in self.table.get_children("")]
        reverse = getattr(self, "sort_column", None) == column and not getattr(self, "sort_reverse", False)
        for index, (_, item) in enumerate(sorted(rows, reverse=reverse)):
            self.table.move(item, "", index)
        self.sort_column, self.sort_reverse = column, reverse

    def save_csv(self):
        if self.result is None or not self.table_records:
            return
        path = filedialog.asksaveasfilename(title="Esporta frequenze", defaultextension=".csv",
                                            initialfile="frequenze_demo.csv" if self.result.demo else "frequenze.csv",
                                            filetypes=[("Elenco CSV", "*.csv")])
        if path:
            try:
                snapshot = DiscoveryResult(scan=self.result, signals=list(self.table_records.values()),
                                           attempted=self.discovery_attempted, total_candidates=self.discovery_total,
                                           rejected=self.discovery_rejected, errors=[], cancelled=self.stop_event.is_set())
                export_csv(path, snapshot)
                self.status.set("Elenco frequenze esportato.")
            except OSError as exc:
                messagebox.showerror("Esportazione", str(exc), parent=self)

    def save_json(self):
        if self.analysis_result is None:
            return
        path = filedialog.asksaveasfilename(title="Esporta analisi", defaultextension=".json",
                                            initialfile="analisi_frequenza.json", filetypes=[("Report JSON", "*.json")])
        if path:
            try:
                export_analysis(path, self.analysis_result, self.analysis_demo, self.analysis_scan_config,
                                self.last_capture_config,
                                modulation_family=self.analysis_record.modulation_family if self.analysis_record else None,
                                analyzed_at=self.analysis_record.analyzed_at if self.analysis_record else None,
                                content=self.content_panel.result.summary() if self.content_panel.result else None,
                                radio_metadata=self.radio_metadata or None)
                self.status.set("Report di analisi esportato.")
            except OSError as exc:
                messagebox.showerror("Esportazione", str(exc), parent=self)

    def _close(self):
        self.closing = True
        self.live_stop_event.set()
        self.content_panel.stop()
        if self.busy:
            self.stop_event.set()
            self.status.set("Chiusura: attendo il rilascio del ricevitore…")
            self._busy_controls(True)
            self.stop_button.configure(state="disabled")
        else:
            self.destroy()

    def destroy(self):
        if hasattr(self, "live_stop_event"):
            self.live_stop_event.set()
        if hasattr(self, "content_panel"):
            self.content_panel.close()
        if getattr(self, "poll_id", None):
            self.after_cancel(self.poll_id)
            self.poll_id = None
        super().destroy()
