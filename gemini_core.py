from typing import List, Tuple, Any, Dict
import numpy as np
from scipy.integrate import solve_ivp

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
planet_radii = [0.387, 0.72, 1.0, 1.5, 5.2, 9.5, 19.2, 30.1]
planet_keys = [
    'MERCURY_ANGLE_DEG', 'VENUS_ANGLE_DEG', 'EARTH_ANGLE_DEG', 'MARS_ANGLE_DEG',
    'JUPITER_ANGLE_DEG', 'SATURN_ANGLE_DEG', 'URANUS_ANGLE_DEG', 'NEPTUNE_ANGLE_DEG'
]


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
    """Return a vectorized n_body_derivs function closure using provided body_masses."""
    masses = np.array(body_masses, dtype=float)
    num_bodies: int = len(body_masses)

    def n_body_derivs(t: float, state: Any) -> np.ndarray:
        s = np.asarray(state).reshape(num_bodies, 4)
        pos = s[:, 0:2]
        vel = s[:, 2:4]

        # Acceleration from Sun at origin (0, 0)
        r_sun_sq = np.maximum(np.sum(pos**2, axis=1), 1e-12)
        r_sun_cubed = np.power(r_sun_sq, 1.5)
        accel_sun = -G * M_SUN * pos / r_sun_cubed[:, np.newaxis]

        # Pairwise accelerations between all bodies
        diff = pos[np.newaxis, :, :] - pos[:, np.newaxis, :]  # shape (N, N, 2)
        r_sq = np.maximum(np.sum(diff**2, axis=2), 1e-12)  # shape (N, N)
        r_cubed = np.power(r_sq, 1.5)

        accel_pairs = G * masses[np.newaxis, :, np.newaxis] * diff / r_cubed[:, :, np.newaxis]
        accel_other = np.sum(accel_pairs, axis=1)

        accel_total = accel_sun + accel_other
        return np.hstack((vel, accel_total)).ravel()

    return n_body_derivs


def classify_orbit(x: float, y: float, vx: float, vy: float, mass_sun: float = 1.0) -> Tuple[str, str, float]:
    """
    Computes orbital eccentricity e and specific orbital energy E relative to Sun.
    Returns (classification_name, color_hex, eccentricity_value).
    - Elliptic:  Green ('#00E676')
    - Parabolic: Orange ('#FF9100')
    - Hyperbolic: Red ('#FF3D00')
    """
    r = np.sqrt(x**2 + y**2)
    if r < 1e-9:
        return "Unknown", "#ffffff", 0.0

    v_sq = vx**2 + vy**2
    gm = G * mass_sun

    spec_energy = 0.5 * v_sq - gm / r
    h = x * vy - y * vx
    ecc_sq = 1.0 + (2.0 * spec_energy * (h**2)) / (gm**2)
    ecc = float(np.sqrt(max(0.0, ecc_sq)))

    if abs(ecc - 1.0) < 0.02:
        return "Parabolic", "#FF9100", ecc
    elif spec_energy < 0 or ecc < 1.0:
        return "Elliptic", "#00E676", ecc
    else:
        return "Hyperbolic", "#FF3D00", ecc


def calculate_aligned_angles(ast_x: float, ast_y: float, ast_vx: float, ast_vy: float) -> Dict[str, float]:
    """
    Calculates initial starting angles for each planet so that each planet is located
    at the intersection point when the incoming asteroid crosses that planet's orbital radius.
    """
    def asteroid_derivs(t: float, state: Any) -> np.ndarray:
        x, y, vx, vy = state
        r_sq = max(float(x**2 + y**2), 1e-12)
        r_cubed = r_sq**1.5
        ax = -G * M_SUN * x / r_cubed
        ay = -G * M_SUN * y / r_cubed
        return np.array([vx, vy, ax, ay])

    # Integrate baseline Keplerian orbit over 300 years
    sol = solve_ivp(
        asteroid_derivs, (0.0, 300.0), [ast_x, ast_y, ast_vx, ast_vy],
        t_eval=np.linspace(0, 300, 30000), rtol=1e-7
    )

    ast_xs, ast_ys = sol.y[0], sol.y[1]
    ast_rs = np.sqrt(ast_xs**2 + ast_ys**2)
    ts = sol.t

    idx_peri = int(np.argmin(ast_rs))
    angles: Dict[str, float] = {}

    for r_planet, key in zip(planet_radii, planet_keys):
        if r_planet >= ast_rs[idx_peri]:
            inbound_rs = ast_rs[:idx_peri + 1]
            idx = int(np.argmin(np.abs(inbound_rs - r_planet)))
        else:
            idx = idx_peri

        t_cross = ts[idx]
        x_cross, y_cross = ast_xs[idx], ast_ys[idx]
        ast_angle_deg = float(np.degrees(np.arctan2(y_cross, x_cross))) % 360.0

        # Planet angular velocity (degrees / year)
        omega_deg = 360.0 / (r_planet ** 1.5)

        # Back-calculate initial planet angle theta_0:
        # theta(t_cross) = theta_0 + omega * t_cross = ast_angle_deg
        theta_0 = (ast_angle_deg - omega_deg * t_cross) % 360.0
        angles[key] = round(float(theta_0), 2)

    return angles



