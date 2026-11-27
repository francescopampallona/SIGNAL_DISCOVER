"""Receive-only scan presets. Band choice never assigns a modulation label."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ScanBand:
    name: str
    start_mhz: float
    end_mhz: float
    bin_khz: float
    description: str


# MW carriers in Region 1 end at 1602 kHz; the upper channel edge is 1606.5.
# HackRF's specified range starts at 1 MHz: do not advertise full MW coverage.
# HF broadcast allocations: https://www.itu.int/en/ITU-R/terrestrial/broadcast/Pages/bands.aspx
BANDS = (
    ScanBand("Intero spettro · 1–6000 MHz", 1, 6000, 100,
             "Ricerca ampia. Per segnali stretti scegli una banda e bin più piccoli."),
    ScanBand("FM · 88–108 MHz", 88, 108, 100,
             "Radio FM: bin da 100 kHz. La modulazione viene verificata sui campioni ricevuti."),
    ScanBand("AM · onde medie (parziale)", 1, 1.6065, 3,
             "1000–1606,5 kHz. HackRF è dichiarato da 1 MHz: la parte inferiore delle onde medie "
             "è esclusa. Servono un’antenna adatta e bin piccoli (3 kHz)."),
    ScanBand("AM · onde corte 49 m", 5.9, 6.2, 3,
             "5900–6200 kHz. Ricerca radiodiffusione in onde corte con bin da 3 kHz. "
             "Ricezione dipendente da antenna HF, orario e propagazione."),
    ScanBand("AM · onde corte 31 m", 9.4, 9.9, 3,
             "9400–9900 kHz. Ricerca radiodiffusione in onde corte con bin da 3 kHz. "
             "La scelta della banda non garantisce un segnale AM ricevibile."),
    ScanBand("Banda · 430–440 MHz", 430, 440, 100,
             "Ricerca UHF. Per segnali stretti puoi ridurre i bin FFT."),
    ScanBand("Banda · 2400–2500 MHz", 2400, 2500, 100,
             "Ricerca nella banda 2,4 GHz. Un segnale rilevato può restare non classificato."),
)
