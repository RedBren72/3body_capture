from typing import Any, Generator, List
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from scipy.integrate import solve_ivp
import logging

from gemini_core import get_orbit_state, make_n_body_derivs, planet_masses

DEFAULT_CONFIG = {
    'MERCURY_ANGLE_DEG': 200.0,
    'VENUS_ANGLE_DEG': 180.0,
    'EARTH_ANGLE_DEG': 179.0,
    'MARS_ANGLE_DEG': 168.0,
    'JUPITER_ANGLE_DEG': 209.95,
    'SATURN_ANGLE_DEG': 190.8,
    'URANUS_ANGLE_DEG': 342.1,
    'NEPTUNE_ANGLE_DEG': 23.65,
    'AST_X': 30.0,
    'AST_Y': 20.0,
    'AST_VX': -0.7,
    'AST_VY': -0.7,
    'M_AST': 0.00001,
}


def start_screen() -> dict[str, float]:
    from matplotlib.widgets import TextBox

    fig_si, ax_si = plt.subplots(figsize=(6, 4))
    plt.subplots_adjust(left=0.3, bottom=0.25)
    ax_si.set_axis_off()
    ax_si.set_title('Asteroid Start Configuration')

    text_boxes = {}
    labels = [
        ('AST_X', 'Ast X (AU)'),
        ('AST_Y', 'Ast Y (AU)'),
        ('AST_VX', 'Ast Vx (AU/yr)'),
        ('AST_VY', 'Ast Vy (AU/yr)'),
        ('M_AST', 'Ast Mass (solar)')
    ]

    for i, (key, label) in enumerate(labels):
        axbox = fig_si.add_axes([0.05, 0.7 - i * 0.12, 0.2, 0.06])
        tb = TextBox(axbox, label, initial=str(DEFAULT_CONFIG.get(key, '')))
        text_boxes[key] = tb

    start_pressed = {'value': False}

    def on_start(event: Any) -> None:
        start_pressed['value'] = True

    start_ax = fig_si.add_axes([0.4, 0.05, 0.2, 0.1])
    start_btn = Button(start_ax, 'Start', color='#4CAF50', hovercolor='#66BB6A')
    start_btn.on_clicked(on_start)

    while not start_pressed['value']:
        plt.pause(0.1)

    cfg = DEFAULT_CONFIG.copy()
    for k, tb in text_boxes.items():
        try:
            cfg[k] = float(tb.text)
        except Exception:
            cfg[k] = DEFAULT_CONFIG[k]

    plt.close(fig_si)
    return cfg


def run_simulation(cfg: dict, verbose: bool = False) -> None:
    # Build state
    MERCURY_ANGLE_DEG = cfg.get('MERCURY_ANGLE_DEG', DEFAULT_CONFIG['MERCURY_ANGLE_DEG'])
    VENUS_ANGLE_DEG = cfg.get('VENUS_ANGLE_DEG', DEFAULT_CONFIG['VENUS_ANGLE_DEG'])
    EARTH_ANGLE_DEG = cfg.get('EARTH_ANGLE_DEG', DEFAULT_CONFIG['EARTH_ANGLE_DEG'])
    MARS_ANGLE_DEG = cfg.get('MARS_ANGLE_DEG', DEFAULT_CONFIG['MARS_ANGLE_DEG'])
    JUPITER_ANGLE_DEG = cfg.get('JUPITER_ANGLE_DEG', DEFAULT_CONFIG['JUPITER_ANGLE_DEG'])
    SATURN_ANGLE_DEG = cfg.get('SATURN_ANGLE_DEG', DEFAULT_CONFIG['SATURN_ANGLE_DEG'])
    URANUS_ANGLE_DEG = cfg.get('URANUS_ANGLE_DEG', DEFAULT_CONFIG['URANUS_ANGLE_DEG'])
    NEPTUNE_ANGLE_DEG = cfg.get('NEPTUNE_ANGLE_DEG', DEFAULT_CONFIG['NEPTUNE_ANGLE_DEG'])

    AST_X = cfg.get('AST_X', DEFAULT_CONFIG['AST_X'])
    AST_Y = cfg.get('AST_Y', DEFAULT_CONFIG['AST_Y'])
    AST_VX = cfg.get('AST_VX', DEFAULT_CONFIG['AST_VX'])
    AST_VY = cfg.get('AST_VY', DEFAULT_CONFIG['AST_VY'])
    M_AST = cfg.get('M_AST', DEFAULT_CONFIG['M_AST'])

    mercury_state = get_orbit_state(0.387, MERCURY_ANGLE_DEG, 1.0)
    venus_state = get_orbit_state(0.72, VENUS_ANGLE_DEG, 1.0)
    earth_state = get_orbit_state(1.0, EARTH_ANGLE_DEG, 1.0)
    mars_state = get_orbit_state(1.5, MARS_ANGLE_DEG, 1.0)
    jup_state = get_orbit_state(5.2, JUPITER_ANGLE_DEG, 1.0)
    sat_state = get_orbit_state(9.5, SATURN_ANGLE_DEG, 1.0)
    uranus_state = get_orbit_state(19.2, URANUS_ANGLE_DEG, 1.0)
    neptune_state = get_orbit_state(30.1, NEPTUNE_ANGLE_DEG, 1.0)

    body_masses = [M_AST] + planet_masses
    n_body_derivs = make_n_body_derivs(body_masses)

    state0: List[float] = [AST_X, AST_Y, AST_VX, AST_VY] + mercury_state + venus_state + earth_state + mars_state + jup_state + sat_state + uranus_state + neptune_state
    t_eval = np.linspace(0, 2000, 2000)

    if verbose:
        logging.info("Starting solver")

    sol = solve_ivp(n_body_derivs, (0, 2000), state0, t_eval=t_eval, rtol=1e-10)

    if verbose:
        logging.info("Solver finished")

    # Animation
    fig, ax = plt.subplots(figsize=(8, 8))
    plt.subplots_adjust(bottom=0.25)
    ax.set_facecolor('#020210')
    ax.set_xlim(-35, 35); ax.set_ylim(-35, 35); ax.set_aspect('equal')
    ax.plot(0, 0, 'yo', markersize=10, label="Sun")

    ast_line, = ax.plot([], [], 'r-', lw=0.8, alpha=0.5)
    ast_dot, = ax.plot([], [], 'ro', markersize=4, label="Asteroid")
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

    frame_step = {'value': 1}
    dec10_ax = fig.add_axes((0.05, 0.05, 0.09, 0.04))
    dec10_button = Button(dec10_ax, '-10', color='#666666', hovercolor='#999999')
    dec1_ax = fig.add_axes((0.16, 0.05, 0.09, 0.04))
    dec1_button = Button(dec1_ax, '-1', color='#666666', hovercolor='#999999')
    pause_ax = fig.add_axes((0.36, 0.05, 0.12, 0.04))
    pause_button = Button(pause_ax, 'Pause', color='#888888', hovercolor='#bbbbbb')
    inc1_ax = fig.add_axes((0.61, 0.05, 0.09, 0.04))
    inc1_button = Button(inc1_ax, '+1', color='#666666', hovercolor='#999999')
    inc10_ax = fig.add_axes((0.72, 0.05, 0.09, 0.04))
    inc10_button = Button(inc10_ax, '+10', color='#666666', hovercolor='#999999')
    is_paused = {'value': False}
    rate_text = ax.text(0.5, 0.02, '', transform=fig.transFigure, color='white', fontsize=9, ha='center', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))

    def adjust_rate(delta: int) -> None:
        frame_step['value'] += delta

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
        else:
            pause_button.label.set_text('Pause')

    dec10_button.on_clicked(on_dec10_clicked)
    dec1_button.on_clicked(on_dec1_clicked)
    inc1_button.on_clicked(on_inc1_clicked)
    inc10_button.on_clicked(on_inc10_clicked)
    pause_button.on_clicked(on_pause_clicked)

    def update(i: int):
        ast_x = sol.y[0, i]
        ast_y = sol.y[1, i]
        ast_line.set_data(sol.y[0, :i], sol.y[1, :i])
        ast_dot.set_data([ast_x], [ast_y])
        dist = np.sqrt(ast_x**2 + ast_y**2)
        center_x = ast_x / 2.0
        center_y = ast_y / 2.0
        view_half_span = np.clip(dist / 2.0 * 1.5 + 1.0, 5.0, 35.0)
        ax.set_xlim(center_x - view_half_span, center_x + view_half_span)
        ax.set_ylim(center_y - view_half_span, center_y + view_half_span)
        if frame_step['value'] == 0:
            is_paused['value'] = True
            pause_button.label.set_text('Play')
        rate_text.set_text(f"Rate: {frame_step['value']} steps/frame")
        mercury_dot.set_data([sol.y[4, i]], [sol.y[5, i]])
    
    def frame_generator() -> Generator[int, None, None]:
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
    ax.axis('off')
    plt.show()
