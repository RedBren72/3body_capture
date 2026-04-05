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

```bash
python gemini.py
```

The simulation will display an animated visualization of the asteroid trajectory within the gravitational influence of the solar system planets.

## Configuration

Edit the USER CONFIGURATION SECTION in `gemini.py` to adjust:

- **Planet Angles**: Starting angular positions of each planet (0 = right, 90 = top, 180 = left, 270 = bottom)
- **Asteroid Starting State**: Initial position (x, y) in AU (Astronomical Units)
- **Asteroid Velocity**: Initial velocity components (vx, vy) in AU/Year

## Physics

The simulator uses:
- Gravitational constant: G = 4π²
- Distance unit: AU (Astronomical Units)
- Time unit: Year
- Solar masses and orbital radii based on real solar system data

## License

MIT
