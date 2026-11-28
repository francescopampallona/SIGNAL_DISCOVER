"""Digital broadcast tuning plans; expected networks are not decoded identities."""
from dataclasses import dataclass


@dataclass(frozen=True)
class DigitalChannel:
    key: str
    channel: str
    frequency_hz: float
    system: str
    bandwidth_hz: float
    expected: str = ""


LOCAL_DAB = (
    DigitalChannel("dab-7c", "7C", 192352000., "DAB+", 1536000., "Rai · area Catania"),
    DigitalChannel("dab-6d", "6D", 187072000., "DAB+", 1536000., "Rai · Sicilia occidentale"),
)
LOCAL_TV = (
    DigitalChannel("tv-26", "26", 514000000., "DVB-T/T2", 8000000., "Rai A · alternativa riportata da Televideo"),
    DigitalChannel("tv-27", "27", 522000000., "DVB-T/T2", 8000000., "Rai A · Monte Lauro"),
    DigitalChannel("tv-37", "37", 602000000., "DVB-T/T2", 8000000., "Rai MR10 · Monte Lauro"),
    DigitalChannel("tv-40", "40", 626000000., "DVB-T/T2", 8000000., "Rai B · Monte Lauro"),
)
# Explicit group starts matter: the raster has alternating 6.992/7.008-MHz
# spacing, rather than a constant increment between television channel groups.
_DAB_GROUP_STARTS = (174.928, 181.936, 188.928, 195.936, 202.928, 209.936, 216.928, 223.936)
DAB_CHANNELS = tuple(DigitalChannel(f"dab-{group}{letter.lower()}", f"{group}{letter}",
    round((start + index * 1.712) * 1e6), "DAB+", 1536000.)
    for group, start in enumerate(_DAB_GROUP_STARTS, 5) for index, letter in enumerate("ABCD"))
DAB_CHANNELS += tuple(DigitalChannel(f"dab-13{letter.lower()}", f"13{letter}", frequency * 1e6,
    "DAB+", 1536000.) for letter, frequency in zip("ABCDEF", (230.784, 232.496, 234.208, 235.776, 237.488, 239.200)))

PROFILES = {
    "Rai · Caltagirone (radio e TV)": LOCAL_DAB + LOCAL_TV,
    "Rai · radio DAB+": LOCAL_DAB,
    "Rai · TV digitale": LOCAL_TV,
    "DAB+ · tutti i blocchi VHF": DAB_CHANNELS,
    "TV · tutti i canali UHF (21–48)": tuple(DigitalChannel(
        f"tv-{channel}", str(channel), (474 + (channel - 21) * 8) * 1e6,
        "DVB-T/T2", 8000000.) for channel in range(21, 49)),
}
