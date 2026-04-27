import argparse
import logging
from datetime import datetime
from typing import Any, Dict, cast

# --- DEFAULT CONFIGURATION ---
# Values chosen to represent a "dinosaur killer" asteroid by default.
"""CLI entrypoint that delegates to modularized core and UI code."""

from gemini_ui import start_screen, run_simulation  # type: ignore


def main_cli() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--verbose', '-v', action='store_true', help='Print chosen configuration to terminal and log to file')
    p.add_argument('--headless', action='store_true', help='Run in CLI headless mode (no GUI)')
    args = p.parse_args()

    if args.verbose:
        ts = datetime.now().strftime('%Y%m%d%H%M%S')
        fname = f'3body_{ts}.log'
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s', filename=fname)
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        console.setFormatter(logging.Formatter('%(asctime)s %(levelname)s: %(message)s'))
        logging.getLogger('').addHandler(console)

    if args.headless:
        # simple CLI prompt fallback
        cfg: Dict[str, Any] = {}
        defaults: Dict[str, Any] = run_simulation.__globals__.get('DEFAULT_CONFIG', {})
        for k in ('AST_X', 'AST_Y', 'AST_VX', 'AST_VY', 'M_AST'):
            val = input(f"{k} [{defaults.get(k)}]: ")
            cfg[k] = float(val) if val.strip() else defaults.get(k)
    else:
        cfg = cast(Dict[str, Any], start_screen())

    if args.verbose:
        logging.info('Chosen configuration:')
        for kk, vv in cfg.items():
            logging.info(f'  {kk}: {str(vv)}')

    run_simulation(cfg, verbose=args.verbose)


if __name__ == '__main__':
    main_cli()

