from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Signal Discover — scanner e analizzatore HackRF One")
    parser.add_argument("--demo", action="store_true", help="Usa segnali sintetici, senza hardware")
    args = parser.parse_args()
    from .gui import Application
    Application(demo=args.demo).mainloop()


if __name__ == "__main__":
    main()
