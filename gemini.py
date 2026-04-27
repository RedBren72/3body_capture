from typing import Generator, List, Tuple, Any
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button
from scipy.integrate import solve_ivp

# --- USER CONFIGURATION SECTION ---
# 1. Planet Angles (0 is right, 90 is top, 180 is left, 270 is bottom)
MERCURY_ANGLE_DEG = 200.0
VENUS_ANGLE_DEG = 180.0
EARTH_ANGLE_DEG = 179.0
MARS_ANGLE_DEG = 168.0
JUPITER_ANGLE_DEG = 209.95
SATURN_ANGLE_DEG = 190.8
URANUS_ANGLE_DEG = 342.1
NEPTUNE_ANGLE_DEG = 023.65

# 2. Asteroid Starting State
AST_X, AST_Y = 30.0, 20.0   # Start position (AU)
AST_VX, AST_VY = -0.7, -0.7 # Initial velocity (AU/Year) - for eccentricity ~1.001
# ----------------------------------

# Physics Constants
G: float = 4 * np.pi**2
M_SUN: float = 1.0
M_AST: float = 0.5  # asteroid mass in solar masses (default, adjust as needed)
M_MERC: float = 0.00000017
M_VENUS: float = 0.00000245
M_EARTH: float = 0.000003
M_MARS: float = 0.00000107
M_JUP: float = 0.001
M_SAT: float = 0.0003
M_URANUS: float = 0.000046
M_NEPTUNE: float = 0.000054

def get_orbit_state(radius: float, angle_deg: float, mass_sun: float) -> List[float]:
    """Calculates x, y and stable orbital vx, vy for a planet."""
    rad: float = np.radians(angle_deg)
    x: float = radius * np.cos(rad)
    y: float = radius * np.sin(rad)
    v_mag: float = np.sqrt(G * mass_sun / radius)
    vx: float = -v_mag * np.sin(rad)
    vy: float = v_mag * np.cos(rad)
    return [x, y, vx, vy]

# Calculate Planet States in solar system order: Mercury -> Neptune
mercury_state = get_orbit_state(0.387, MERCURY_ANGLE_DEG, M_SUN)
venus_state = get_orbit_state(0.72, VENUS_ANGLE_DEG, M_SUN)
earth_state = get_orbit_state(1.0, EARTH_ANGLE_DEG, M_SUN)
mars_state = get_orbit_state(1.5, MARS_ANGLE_DEG, M_SUN)
jup_state = get_orbit_state(5.2, JUPITER_ANGLE_DEG, M_SUN)
sat_state = get_orbit_state(9.5, SATURN_ANGLE_DEG, M_SUN)
uranus_state = get_orbit_state(19.2, URANUS_ANGLE_DEG, M_SUN)
neptune_state = get_orbit_state(30.1, NEPTUNE_ANGLE_DEG, M_SUN)

planet_masses = [M_MERC, M_VENUS, M_EARTH, M_MARS, M_JUP, M_SAT, M_URANUS, M_NEPTUNE]
# Body masses in state order: asteroid, planets (Sun is fixed at origin and handled separately)
body_masses = [M_AST] + planet_masses
planet_names = ['Mercury', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune']

def n_body_derivs(t: float, state: np.ndarray) -> List[float]:
    # bodies in state: asteroid + 8 planets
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

        # start with gravitational acceleration from Sun (Sun fixed at origin)
        ax, ay = accel(x, y, 0, 0, M_SUN)

        # gravitational acceleration from all other bodies in state (including asteroid)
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

# Solve
state0: List[float] = [AST_X, AST_Y, AST_VX, AST_VY] + mercury_state + venus_state + earth_state + mars_state + jup_state + sat_state + uranus_state + neptune_state
t_eval: np.ndarray = np.linspace(0, 2000, 2000)
sol: Any = solve_ivp(n_body_derivs, (0, 2000), state0, t_eval=t_eval, rtol=1e-10)

# Animation Setup
fig: Any
ax: Any
fig, ax = plt.subplots(figsize=(8, 8))  # type: ignore
plt.subplots_adjust(bottom=0.25)
ax.set_facecolor('#020210')
ax.set_xlim(-35, 35); ax.set_ylim(-35, 35); ax.set_aspect('equal')
ax.plot(0, 0, 'yo', markersize=10, label="Sun")
ast_line, = ax.plot([], [], 'r-', lw=0.8, alpha=0.5)
ast_dot, = ax.plot([], [], 'ro', markersize=4, label="3I/ATLAS")
mercury_dot, = ax.plot([], [], 'o', color='#cccc99', markersize=3, label="Mercury")
venus_dot, = ax.plot([], [], 'o', color='#f5deb3', markersize=4, label="Venus")
earth_dot, = ax.plot([], [], 'co', markersize=4, label="Earth")
mars_dot, = ax.plot([], [], 'o', color='#ff6600', markersize=4, label="Mars")
jup_dot, = ax.plot([], [], 'go', markersize=7, label="Jupiter")
sat_dot, = ax.plot([], [], 'bo', markersize=6, label="Saturn")
uranus_dot, = ax.plot([], [], 'o', color='#00ccff', markersize=5, label="Uranus")
neptune_dot, = ax.plot([], [], 'o', color='#4169e1', markersize=5, label="Neptune")

angle_text: Any = ax.text(0.01, 0.99, '', transform=ax.transAxes, color='white', fontsize=8, va='top', ha='left', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))
year_text: Any = ax.text(0.99, 0.99, '', transform=ax.transAxes, color='white', fontsize=9, va='top', ha='right', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))
orbit_text: Any = ax.text(0.99, 0.92, '', transform=ax.transAxes, color='white', fontsize=9, va='top', ha='right', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))

# Add control widgets: playback rate buttons and pause.
# `frame_step['value']` is the number of timesteps advanced per animation frame.
frame_step: dict[str, int] = {'value': 1}

# Buttons: decrease by 10, decrease by 1, pause/play, increase by 1, increase by 10
dec10_ax: Any = fig.add_axes((0.05, 0.05, 0.09, 0.04))
dec10_button: Any = Button(dec10_ax, '-10', color='#666666', hovercolor='#999999')

dec1_ax: Any = fig.add_axes((0.16, 0.05, 0.09, 0.04))
dec1_button: Any = Button(dec1_ax, '-1', color='#666666', hovercolor='#999999')

pause_ax: Any = fig.add_axes((0.36, 0.05, 0.12, 0.04))
pause_button: Any = Button(pause_ax, 'Pause', color='#888888', hovercolor='#bbbbbb')

inc1_ax: Any = fig.add_axes((0.61, 0.05, 0.09, 0.04))
inc1_button: Any = Button(inc1_ax, '+1', color='#666666', hovercolor='#999999')

inc10_ax: Any = fig.add_axes((0.72, 0.05, 0.09, 0.04))
inc10_button: Any = Button(inc10_ax, '+10', color='#666666', hovercolor='#999999')

is_paused: dict[str, bool] = {'value': False}

# Display current rate on the plot
rate_text: Any = ax.text(0.5, 0.02, '', transform=fig.transFigure, color='white', fontsize=9, ha='center', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))


def adjust_rate(delta: int) -> None:
    new: int = frame_step['value'] + delta
    # allow negative for reverse and allow zero to pause
    frame_step['value'] = new


def on_dec10_clicked(event: Any) -> None:
    adjust_rate(-10)


def on_dec1_clicked(event: Any) -> None:
    adjust_rate(-1)


def on_inc1_clicked(event: Any) -> None:
    adjust_rate(1)


def on_inc10_clicked(event: Any) -> None:
    adjust_rate(10)


def on_pause_clicked(event: Any) -> None:
    is_paused['value'] = not is_paused['value']
    if is_paused['value']:
        pause_button.label.set_text('Play')
        if ani.event_source is not None:  # type: ignore
            ani.event_source.stop()  # type: ignore
    else:
        pause_button.label.set_text('Pause')
        if ani.event_source is not None:  # type: ignore
            ani.event_source.start()  # type: ignore

dec10_button.on_clicked(on_dec10_clicked)
dec1_button.on_clicked(on_dec1_clicked)
inc1_button.on_clicked(on_inc1_clicked)
inc10_button.on_clicked(on_inc10_clicked)
pause_button.on_clicked(on_pause_clicked)

def update(i: int) -> Tuple[Any, ...]:
    ast_x: Any = sol.y[0, i]  # type: ignore
    ast_y: Any = sol.y[1, i]  # type: ignore
    ast_line.set_data(sol.y[0, :i], sol.y[1, :i])  # type: ignore
    ast_dot.set_data([ast_x], [ast_y])

    # Zoom based on asteroid distance from the Sun (origin).
    dist: Any = np.sqrt(ast_x**2 + ast_y**2)
    # Ensure both asteroid and Sun remain visible, with padding.
    # Center view on midpoint between asteroid and Sun.
    center_x: Any = ast_x / 2.0
    center_y: Any = ast_y / 2.0
    view_half_span: Any = np.clip(dist / 2.0 * 1.5 + 1.0, 5.0, 35.0)

    ax.set_xlim(center_x - view_half_span, center_x + view_half_span)  # type: ignore
    ax.set_ylim(center_y - view_half_span, center_y + view_half_span)  # type: ignore

    # Playback rate controls how many timesteps advance per frame; also adjust interval.
    if hasattr(ani, 'event_source') and ani.event_source is not None:  # type: ignore
        if frame_step['value'] == 0:
            # pause animation
            try:
                ani.event_source.stop()  # type: ignore
            except Exception:
                pass
            is_paused['value'] = True
            pause_button.label.set_text('Play')
        else:
            # resume if previously paused via rate
            if is_paused['value']:
                try:
                    ani.event_source.start()  # type: ignore
                except Exception:
                    pass
                is_paused['value'] = False
                pause_button.label.set_text('Pause')
            interval = 100.0 / max(1, abs(frame_step['value']))
            ani.event_source.interval = int(np.clip(interval, 20, 220))  # type: ignore
    # show current rate (can be negative for reverse, zero for paused)
    rate_text.set_text(f"Rate: {frame_step['value']} steps/frame")

    mercury_dot.set_data([sol.y[4, i]], [sol.y[5, i]])  # type: ignore
    venus_dot.set_data([sol.y[8, i]], [sol.y[9, i]])  # type: ignore
    earth_dot.set_data([sol.y[12, i]], [sol.y[13, i]])  # type: ignore
    mars_dot.set_data([sol.y[16, i]], [sol.y[17, i]])  # type: ignore
    jup_dot.set_data([sol.y[20, i]], [sol.y[21, i]])  # type: ignore
    sat_dot.set_data([sol.y[24, i]], [sol.y[25, i]])  # type: ignore
    uranus_dot.set_data([sol.y[28, i]], [sol.y[29, i]])  # type: ignore
    neptune_dot.set_data([sol.y[32, i]], [sol.y[33, i]])  # type: ignore

    # Compute current heliocentric angles (deg) for each planet.
    def angle(x: float, y: float) -> float:
        a: float = np.degrees(np.arctan2(y, x))
        return (a + 360.0) % 360.0

    mercury_angle: Any = angle(sol.y[4, i], sol.y[5, i])  # type: ignore
    venus_angle: Any = angle(sol.y[8, i], sol.y[9, i])  # type: ignore
    earth_angle: Any = angle(sol.y[12, i], sol.y[13, i])  # type: ignore
    mars_angle: Any = angle(sol.y[16, i], sol.y[17, i])  # type: ignore
    jup_angle: Any = angle(sol.y[20, i], sol.y[21, i])  # type: ignore
    sat_angle: Any = angle(sol.y[24, i], sol.y[25, i])  # type: ignore
    uranus_angle: Any = angle(sol.y[28, i], sol.y[29, i])  # type: ignore
    neptune_angle: Any = angle(sol.y[32, i], sol.y[33, i])  # type: ignore
    ast_angle: Any = angle(ast_x, ast_y)

    angle_text.set_text(
        f"Mercury: {mercury_angle:.1f}°\n"
        f"Venus: {venus_angle:.1f}°\n"
        f"Earth: {earth_angle:.1f}°\n"
        f"Mars: {mars_angle:.1f}°\n"
        f"Jupiter: {jup_angle:.1f}°\n"
        f"Saturn: {sat_angle:.1f}°\n"
        f"Uranus: {uranus_angle:.1f}°\n"
        f"Neptune: {neptune_angle:.1f}°\n"
        f"Asteroid: {ast_angle:.1f}°"
    )

    # Display elapsed Earth years based on time index in t_eval
    year_text.set_text(f"Elapsed: {t_eval[i]:.2f} yr")

    # Compute orbital energy and eccentricity for asteroid relative to Sun
    mu: float = 4 * np.pi**2
    r: Any = dist if dist > 1e-8 else 1e-8
    vx: Any = sol.y[2, i]  # type: ignore
    vy: Any = sol.y[3, i]  # type: ignore
    v: Any = np.sqrt(vx**2 + vy**2)
    E: Any = v**2 / 2 - mu / r
    h: Any = ast_x * vy - ast_y * vx
    ecc: Any = np.sqrt(max(0.0, 1 + (2 * E * h**2) / mu**2))
    orbit_type: str
    if ecc < 0.99:
        orbit_type = 'Elliptical'
    elif ecc > 1.01:
        orbit_type = 'Hyperbolic'
    else:
        orbit_type = 'Parabolic'

    orbit_text.set_text(f"Orbit type: {orbit_type} (e={ecc:.3f})")

    return ast_line, ast_dot, mars_dot, earth_dot, venus_dot, jup_dot, sat_dot, uranus_dot, neptune_dot, angle_text, year_text, orbit_text


def frame_generator() -> Generator[int, None, None]:
    idx: int = 0
    while True:
        yield idx
        idx += frame_step['value']
        if idx >= len(t_eval):
            idx = len(t_eval) - 1
            frame_step['value'] = -1
        if idx < 0:
            idx = 0
            frame_step['value'] = 1

ani = FuncAnimation(fig, update, frames=frame_generator(), interval=10, blit=True)
plt.axis('off')  # type: ignore
plt.show()  # type: ignore
