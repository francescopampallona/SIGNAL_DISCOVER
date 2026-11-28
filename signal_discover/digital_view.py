"""Tk presentation for channelized digital reception; no worker touches widgets."""
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from .digital_channels import PROFILES


class DigitalPanel(ttk.Frame):
    def __init__(self, parent, search, receive, stop, volume):
        super().__init__(parent, style="Panel.TFrame", padding=10)
        self._search, self._receive, self._stop, self._volume = search, receive, stop, volume
        self.results = {}
        self.services = {}
        self.busy = False
        self.active = False
        self._image = None
        controls = ttk.Frame(self, style="Panel.TFrame")
        controls.pack(fill="x")
        self.profile = tk.StringVar(value=next(iter(PROFILES)))
        self.profile_box = ttk.Combobox(controls, values=tuple(PROFILES), textvariable=self.profile,
                                        state="readonly", width=34)
        self.profile_box.pack(side="left", padx=(0, 8))
        self.search_button = ttk.Button(controls, text="Cerca multiplex e programmi", command=self._request_search)
        self.search_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="Ferma", command=self._stop, state="disabled")
        self.stop_button.pack(side="right")
        self.status = tk.StringVar(value="Scegli un profilo e avvia la ricerca. I nomi Rai nel profilo sono frequenze attese, non identificazioni ricevute.")
        self.status_label = ttk.Label(self, textvariable=self.status, style="Muted.TLabel", wraplength=900)
        self.status_label.pack(anchor="w", fill="x", pady=(8, 6))
        table_frame = ttk.Frame(self, style="Panel.TFrame")
        self.table_frame = table_frame
        table_frame.pack(fill="both", expand=True)
        self.table = ttk.Treeview(table_frame, columns=("channel", "frequency", "system", "name", "state"),
                                 show="headings", height=8, selectmode="browse")
        for key, label, width in (("channel", "Canale", 65), ("frequency", "MHz", 100),
                                 ("system", "Sistema", 115), ("name", "Multiplex ricevuto", 225),
                                 ("state", "Risultato", 270)):
            self.table.heading(key, text=label)
            self.table.column(key, width=width, minwidth=55, stretch=key in ("name", "state"))
        self.table.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(table_frame, command=self.table.yview)
        scroll.pack(side="right", fill="y")
        self.table.configure(yscrollcommand=scroll.set)
        self.table.bind("<<TreeviewSelect>>", self._selected)
        row = ttk.Frame(self, style="Panel.TFrame")
        row.pack(fill="x", pady=8)
        ttk.Label(row, text="Programma", style="Muted.TLabel").pack(side="left", padx=(0, 8))
        self.service = tk.StringVar()
        self.service_box = ttk.Combobox(row, state="readonly", textvariable=self.service, width=38)
        self.service_box.pack(side="left", padx=(0, 8))
        self.service_box.bind("<<ComboboxSelected>>", self._service_selected)
        self.receive_button = ttk.Button(row, text="Avvia ricezione", command=self._request_receive, state="disabled")
        self.receive_button.pack(side="left")
        self.volume = tk.DoubleVar(value=25.)
        ttk.Label(row, text="Volume", style="Muted.TLabel").pack(side="left", padx=(15, 5))
        ttk.Scale(row, from_=0, to=100, variable=self.volume, length=100,
                  command=lambda value: self._volume(float(value) / 100)).pack(side="left")
        self.details = tk.StringVar(value="La ricerca richiede alcuni secondi per canale per leggere i dati trasmessi.")
        details_frame = ttk.Frame(self, style="Panel.TFrame")
        details_frame.pack(fill="x")
        self.details_text = tk.Text(details_frame, height=3, wrap="word", font=("Segoe UI", 9),
                                    background="#172337", foreground="#9cacc3", relief="flat",
                                    borderwidth=0, highlightthickness=0, state="disabled")
        self.details_text.pack(side="left", fill="x", expand=True)
        details_scroll = ttk.Scrollbar(details_frame, command=self.details_text.yview)
        details_scroll.pack(side="right", fill="y")
        self.details_text.configure(yscrollcommand=details_scroll.set)
        self.details.trace_add("write", self._show_details)
        self._show_details()
        self.video = ttk.Label(self, anchor="center", text="Il video decodificato apparirà qui.", style="Muted.TLabel")
        self.video.pack(fill="both", expand=True, pady=(8, 0))
        self.bind("<Configure>", lambda event: self.status_label.configure(wraplength=max(250, event.width - 25)))

    def selected(self):
        selection = self.table.selection()
        return self.results.get(selection[0]) if selection else None

    def clear(self):
        self.results.clear()
        self.table.delete(*self.table.get_children())
        self.services.clear()
        self.service_box.configure(values=())
        self.service.set("")
        self.details.set("La ricerca richiede alcuni secondi per canale per leggere i dati trasmessi.")
        self.clear_video()
        self._buttons()

    def update_result(self, result):
        key = result["key"]
        self.results[key] = dict(result)
        values = (result.get("channel", ""), f"{result['frequency_hz'] / 1e6:.6f}",
                  result.get("system", ""), result.get("name") or "—", result.get("message", ""))
        if self.table.exists(key):
            self.table.item(key, values=values)
        else:
            self.table.insert("", "end", iid=key, values=values)
        if not self.table.selection() or result.get("services") and not self.selected().get("services"):
            self.table.selection_set(key)
        if self.table.selection() == (key,):
            self._selected()

    def _selected(self, _event=None):
        result = self.selected()
        previous = self.service.get()
        self.services = {}
        if result:
            for entry in result.get("services", ()):
                label = f"{entry.get('label') or entry['id']} · {entry['id']}"
                self.services[label] = dict(entry)
        labels = tuple(self.services)
        self.service_box.configure(values=labels)
        self.service.set(previous if previous in self.services else labels[0] if labels else "")
        self._service_selected()

    def _service_selected(self, _event=None):
        result = self.selected() or {}
        entry = self.services.get(self.service.get())
        details = result.get("detail", result.get("message", ""))
        hardware = result.get("hardware_stats", {})
        if hardware:
            details += (f"\nAcquisizione {hardware.get('sample_rate', 0) / 1e6:g} MS/s"
                        f" · IQ ricevuti {hardware.get('iq_bytes', 0) / 1e6:.1f} MB"
                        f" · persi {hardware.get('iq_dropped_bytes', 0)} byte"
                        f" · saturazione {hardware.get('adc_clip_fraction', 0):.2%}")
        if entry:
            kind = {"audio": "Audio", "video": "Audio/video", "data": "Dati non riproducibili"}.get(entry.get("kind"), "Servizio")
            access = "Accesso condizionato segnalato" if entry.get("encrypted") else "Nessun accesso condizionato segnalato"
            metadata = " · ".join(value for value in (str(entry.get('label') or entry['id']), kind, entry.get('codec', ''), access) if value)
            details = details + "\n" + metadata
        self.details.set(details)
        self._buttons()

    def _request_search(self):
        if not self.busy:
            self._search(self.profile.get())

    def _request_receive(self):
        result, service = self.selected(), self.services.get(self.service.get())
        if not self.busy and result and service:
            self._receive(result, service)

    def set_busy(self, busy, active=False):
        self.busy, self.active = bool(busy), bool(active)
        self._buttons()

    def _buttons(self):
        self.search_button.configure(state="disabled" if self.busy else "normal")
        self.profile_box.configure(state="disabled" if self.busy else "readonly")
        self.service_box.configure(state="disabled" if self.busy else "readonly")
        selected = self.services.get(self.service.get(), {})
        playable = selected.get("kind") in ("audio", "video") and not selected.get("encrypted")
        self.receive_button.configure(state="normal" if not self.busy and playable else "disabled")
        self.stop_button.configure(state="normal" if self.active else "disabled")
        self.table.configure(selectmode="none" if self.busy else "browse")

    def _show_details(self, *_args):
        self.details_text.configure(state="normal")
        self.details_text.delete("1.0", "end")
        self.details_text.insert("1.0", self.details.get())
        self.details_text.configure(state="disabled")
        self.details_text.see("end")

    def clear_video(self):
        self._image = None
        self.table.configure(height=8)
        self.table_frame.pack_configure(expand=True)
        self.video.configure(image="", text="Il video decodificato apparirà qui.")

    def show_frame(self, frame):
        # Frames arrive already rate-limited by the player; only Tk owns images.
        if self._image is None:
            self.table.configure(height=3)
            self.table_frame.pack_configure(expand=False)
            self.update_idletasks()
        picture = Image.fromarray(frame)
        picture.thumbnail((max(160, self.video.winfo_width() - 10), max(32, min(360, self.video.winfo_height() - 4))))
        self._image = ImageTk.PhotoImage(picture, master=self)
        self.video.configure(image=self._image, text="")
