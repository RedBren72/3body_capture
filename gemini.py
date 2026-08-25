"""CLI entrypoint that delegates to modularized core and UI code."""

import argparse
import logging
from datetime import datetime
from typing import Any, Dict, cast

from gemini_ui import load_config, start_screen, run_simulation


def main_cli() -> None:
    p = argparse.ArgumentParser(description="3-Body Capture Simulator")
    p.add_argument('--config', '-c', default='gemini.conf', help='Path to configuration file (default: gemini.conf)')
    p.add_argument('--verbose', '-v', action='store_true', help='Print chosen configuration to terminal and log to file')
    p.add_argument('--headless', action='store_true', help='Run in CLI headless mode (no GUI)')
    args = p.parse_args()

    default_config = load_config(args.config)

    if args.verbose:
        ts = datetime.now().strftime('%Y%m%d%H%M%S')
        fname = f'3body_{ts}.log'
        handlers: list[logging.Handler] = [
            logging.FileHandler(fname),
            logging.StreamHandler()
        ]
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s %(levelname)s: %(message)s',
            handlers=handlers
        )

    if args.headless:
        # Simple CLI prompt fallback
        cfg: Dict[str, Any] = {}
        for k, v in default_config.items():
            val = input(f"{k} [{v}]: ")
            if val.strip():
                try:
                    cfg[k] = float(val.strip())
                except ValueError:
                    print(f"Invalid input '{val}', using default {v}")
                    cfg[k] = v
            else:
                cfg[k] = v
        run_simulation(cfg, verbose=args.verbose)
    else:
        while True:
            res = start_screen()
            if res is None:
                break
            cfg = cast(Dict[str, Any], res)

            if args.verbose:
                logging.info('Chosen configuration:')
                for kk, vv in cfg.items():
                    logging.info(f'  {kk}: {str(vv)}')

            action = run_simulation(cfg, verbose=args.verbose)
            if action != 'back':
                break


if __name__ == '__main__':
    main_cli()


