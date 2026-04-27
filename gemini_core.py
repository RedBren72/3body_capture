from typing import List, Tuple, Any
import numpy as np

# Physics Constants
G: float = 4 * np.pi**2
M_SUN: float = 1.0

# Planet masses
M_MERC: float = 0.00000017
M_VENUS: float = 0.00000245
M_EARTH: float = 0.000003
M_MARS: float = 0.00000107
M_JUP: float = 0.001
M_SAT: float = 0.0003
M_URANUS: float = 0.000046
M_NEPTUNE: float = 0.000054

planet_masses = [M_MERC, M_VENUS, M_EARTH, M_MARS, M_JUP, M_SAT, M_URANUS, M_NEPTUNE]
planet_names = ['Mercury', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune']


def get_orbit_state(radius: float, angle_deg: float, mass_sun: float) -> List[float]:
    """Calculates x, y and stable orbital vx, vy for a planet."""
    rad: float = np.radians(angle_deg)
    x: float = radius * np.cos(rad)
    y: float = radius * np.sin(rad)
    v_mag: float = np.sqrt(G * mass_sun / radius)
    vx: float = -v_mag * np.sin(rad)
    vy: float = v_mag * np.cos(rad)
    return [x, y, vx, vy]


def make_n_body_derivs(body_masses: List[float]):
    """Return an n_body_derivs function closure using provided body_masses."""
    def n_body_derivs(t: float, state: Any) -> List[float]:
        num_bodies: int = len(body_masses)

        def accel(p1x: float, p1y: float, p2x: float, p2y: float, m2: float) -> Tuple[float, float]:
            dx: float = p2x - p1x
            dy: float = p2y - p1y
            r: float = np.sqrt(dx**2 + dy**2 + 1e-4)
            return G * m2 * dx / r**3, G * m2 * dy / r**3

        deriv: List[float] = []
        for i in range(num_bodies):
            ix: int = 4 * i
            x: float = state[ix]
            y: float = state[ix+1]
            vx: float = state[ix+2]
            vy: float = state[ix+3]

            ax, ay = accel(x, y, 0, 0, M_SUN)

            for j in range(num_bodies):
                if i == j:
                    continue
                jx: int = 4 * j
                px: float = state[jx]
                py: float = state[jx+1]
                pm: float = body_masses[j]
                pax, pay = accel(x, y, px, py, pm)
                ax += pax
                ay += pay

            deriv.extend([vx, vy, ax, ay])

        return deriv

    return n_body_derivs
