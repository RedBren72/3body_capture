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
AST_VX, AST_VY = -1.11, -1.0 # Initial velocity (AU/Year) - for eccentricity ~1.001
# ----------------------------------

# Physics Constants
G = 4 * np.pi**2
M_SUN = 1.0
M_MERC, M_VENUS, M_EARTH, M_MARS, M_JUP, M_SAT, M_URANUS, M_NEPTUNE = 0.00000017, 0.00000245, 0.000003, 0.000107, 0.001, 0.0003, 0.000046, 0.000054

def get_orbit_state(radius, angle_deg, mass_sun):
    """Calculates x, y and stable orbital vx, vy for a planet."""
    rad = np.radians(angle_deg)
    x = radius * np.cos(rad)
    y = radius * np.sin(rad)
    v_mag = np.sqrt(G * mass_sun / radius)
    vx = -v_mag * np.sin(rad)
    vy = v_mag * np.cos(rad)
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
planet_names = ['Mercury', 'Venus', 'Earth', 'Mars', 'Jupiter', 'Saturn', 'Uranus', 'Neptune']

def n_body_derivs(t, state):
    # 9 bodies: asteroid + 8 planets
    num_bodies = 1 + len(planet_masses)

    def accel(p1x, p1y, p2x, p2y, m2):
        dx, dy = p2x - p1x, p2y - p1y
        r = np.sqrt(dx**2 + dy**2 + 1e-4)
        return G * m2 * dx / r**3, G * m2 * dy / r**3

    deriv = []
    for i in range(num_bodies):
        ix = 4 * i
        x, y, vx, vy = state[ix], state[ix+1], state[ix+2], state[ix+3]

        # gravitational acceleration from Sun
        ax, ay = accel(x, y, 0, 0, M_SUN)

        # gravitational acceleration from planets (skip self term for planets)
        for j, pm in enumerate(planet_masses, start=1):
            jx = 4 * j
            px, py = state[jx], state[jx+1]
            if i == j:
                continue
            pax, pay = accel(x, y, px, py, pm)
            ax += pax
            ay += pay

        deriv.extend([vx, vy, ax, ay])

    return deriv

# Solve
state0 = [AST_X, AST_Y, AST_VX, AST_VY] + mercury_state + venus_state + earth_state + mars_state + jup_state + sat_state + uranus_state + neptune_state
t_eval = np.linspace(0, 2000, 2000)
sol = solve_ivp(n_body_derivs, (0, 2000), state0, t_eval=t_eval, rtol=1e-10)

# Animation Setup
fig, ax = plt.subplots(figsize=(8, 8))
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

angle_text = ax.text(0.01, 0.99, '', transform=ax.transAxes, color='white', fontsize=8, va='top', ha='left', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))
year_text = ax.text(0.99, 0.99, '', transform=ax.transAxes, color='white', fontsize=9, va='top', ha='right', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))
orbit_text = ax.text(0.99, 0.92, '', transform=ax.transAxes, color='white', fontsize=9, va='top', ha='right', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))

# Add control widgets: speed slider and playback buttons.
frame_step = {'value': 1}

speed_ax = fig.add_axes([0.2, 0.15, 0.65, 0.03], facecolor='black')
speed_slider = Slider(speed_ax, 'Speed', 0.2, 3.0, valinit=1.0, facecolor='#1aaf5d')

rewind_ax = fig.add_axes([0.2, 0.05, 0.1, 0.04])
rewind_button = Button(rewind_ax, '<< Rewind', color='#666666', hovercolor='#999999')

pause_ax = fig.add_axes([0.45, 0.05, 0.1, 0.04])
pause_button = Button(pause_ax, 'Pause', color='#888888', hovercolor='#bbbbbb')

ffwd_ax = fig.add_axes([0.7, 0.05, 0.1, 0.04])
ffwd_button = Button(ffwd_ax, 'Fast >>', color='#666666', hovercolor='#999999')

is_paused = {'value': False}


def on_rewind_clicked(event):
    frame_step['value'] = -2


def on_fastforward_clicked(event):
    frame_step['value'] = 3


def on_pause_clicked(event):
    is_paused['value'] = not is_paused['value']
    if is_paused['value']:
        pause_button.label.set_text('Play')
        if ani.event_source is not None:
            ani.event_source.stop()
    else:
        pause_button.label.set_text('Pause')
        if ani.event_source is not None:
            ani.event_source.start()

rewind_button.on_clicked(on_rewind_clicked)
ffwd_button.on_clicked(on_fastforward_clicked)
pause_button.on_clicked(on_pause_clicked)

def update(i):
    ast_x, ast_y = sol.y[0, i], sol.y[1, i]
    ast_line.set_data(sol.y[0, :i], sol.y[1, :i])
    ast_dot.set_data([ast_x], [ast_y])

    # Zoom based on asteroid distance from the Sun (origin).
    dist = np.sqrt(ast_x**2 + ast_y**2)
    # Ensure both asteroid and Sun remain visible, with padding.
    # Center view on midpoint between asteroid and Sun.
    center_x = ast_x / 2.0
    center_y = ast_y / 2.0
    view_half_span = np.clip(dist / 2.0 * 1.5 + 1.0, 5.0, 35.0)

    ax.set_xlim(center_x - view_half_span, center_x + view_half_span)
    ax.set_ylim(center_y - view_half_span, center_y + view_half_span)

    # Speed slider now overrides distance-based slowdown: sets fixed playback speed.
    if hasattr(ani, 'event_source') and ani.event_source is not None:
        interval = 100.0 / speed_slider.val
        ani.event_source.interval = int(np.clip(interval, 20, 220))

    mercury_dot.set_data([sol.y[4, i]], [sol.y[5, i]])
    venus_dot.set_data([sol.y[8, i]], [sol.y[9, i]])
    earth_dot.set_data([sol.y[12, i]], [sol.y[13, i]])
    mars_dot.set_data([sol.y[16, i]], [sol.y[17, i]])
    jup_dot.set_data([sol.y[20, i]], [sol.y[21, i]])
    sat_dot.set_data([sol.y[24, i]], [sol.y[25, i]])
    uranus_dot.set_data([sol.y[28, i]], [sol.y[29, i]])
    neptune_dot.set_data([sol.y[32, i]], [sol.y[33, i]])

    # Compute current heliocentric angles (deg) for each planet.
    def angle(x, y):
        a = np.degrees(np.arctan2(y, x))
        return (a + 360.0) % 360.0

    mercury_angle = angle(sol.y[4, i], sol.y[5, i])
    venus_angle = angle(sol.y[8, i], sol.y[9, i])
    earth_angle = angle(sol.y[12, i], sol.y[13, i])
    mars_angle = angle(sol.y[16, i], sol.y[17, i])
    jup_angle = angle(sol.y[20, i], sol.y[21, i])
    sat_angle = angle(sol.y[24, i], sol.y[25, i])
    uranus_angle = angle(sol.y[28, i], sol.y[29, i])
    neptune_angle = angle(sol.y[32, i], sol.y[33, i])
    ast_angle = angle(ast_x, ast_y)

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
    mu = 4 * np.pi**2
    r = dist if dist > 1e-8 else 1e-8
    vx, vy = sol.y[2, i], sol.y[3, i]
    v = np.sqrt(vx**2 + vy**2)
    E = v**2 / 2 - mu / r
    h = ast_x * vy - ast_y * vx
    ecc = np.sqrt(max(0.0, 1 + (2 * E * h**2) / mu**2))
    if ecc < 0.99:
        orbit_type = 'Elliptical'
    elif ecc > 1.01:
        orbit_type = 'Hyperbolic'
    else:
        orbit_type = 'Parabolic'

    orbit_text.set_text(f"Orbit type: {orbit_type} (e={ecc:.3f})")

    return ast_line, ast_dot, mars_dot, earth_dot, venus_dot, jup_dot, sat_dot, uranus_dot, neptune_dot, angle_text, year_text, orbit_text


def frame_generator():
    idx = 0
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
plt.axis('off')
plt.show()
