# 3-Body Capture Simulator

A Python-based N-body gravitational simulator that models the dynamics of asteroids interacting with planets in our solar system.

## Overview

This project simulates the gravitational interactions between an asteroid and the eight planets of our solar system using numerical integration. It visualizes orbital mechanics and studies capture scenarios.

## Features

- **N-body gravitational simulation** using scipy's `solve_ivp` integrator
- **Configurable initial conditions** for asteroid position and velocity
- **Planet angle configuration** to match any desired planetary alignment
- **Interactive visualization** with matplotlib animation
- **Orbital mechanics calculations** based on realistic solar system parameters

## Requirements

- Python 3.7+
- numpy
- matplotlib
- scipy

## Installation

```bash
pip install numpy matplotlib scipy
```

## Usage

Run with GUI configuration dialog:
```bash
python gemini.py
```

Run CLI in headless mode:
```bash
python gemini.py --headless
```

Enable verbose logging to file and console:
```bash
python gemini.py --verbose
```

## Configuration

Default initial parameters are defined in `DEFAULT_CONFIG` inside `gemini_ui.py`:

- **Planet Angles**: Starting angular positions of each planet in degrees (0 = +X axis, 90 = +Y axis, 180 = -X axis, 270 = -Y axis)
- **Asteroid Starting State**: Initial position (x, y) in AU (Astronomical Units)
- **Asteroid Velocity**: Initial velocity components (vx, vy) in AU/Year
- **Asteroid Mass**: Mass ratio relative to Solar mass (default $10^{-5}\text{ M}_\odot$)

## Physics

The simulator uses:
- Gravitational constant: G = 4π²
- Distance unit: AU (Astronomical Units)
- Time unit: Year
- Solar masses and orbital radii based on real solar system data

## License

MIT
