import configparser
import os
from typing import Any, Generator, List, Dict
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from scipy.integrate import solve_ivp
import logging

from gemini_core import (
    get_orbit_state, make_n_body_derivs, planet_masses, classify_orbit,
    calculate_aligned_angles, M_MERC, M_VENUS, M_EARTH, M_MARS, M_JUP, M_SAT, M_URANUS, M_NEPTUNE
)

FALLBACK_CONFIG: Dict[str, float] = {
    'MERCURY_ANGLE_DEG': 179.63,
    'VENUS_ANGLE_DEG': 97.07,
    'EARTH_ANGLE_DEG': 294.26,
    'MARS_ANGLE_DEG': 304.80,
    'JUPITER_ANGLE_DEG': 340.02,
    'SATURN_ANGLE_DEG': 225.00,
    'URANUS_ANGLE_DEG': 337.57,
    'NEPTUNE_ANGLE_DEG': 8.93,
    'AST_X': 30.0,
    'AST_Y': 5.0,
    'AST_VX': -1.5296,
    'AST_VY': -0.5063,
    'M_AST': 0.00001,
}

ASTEROID_KEYS = ['AST_X', 'AST_Y', 'AST_VX', 'AST_VY', 'M_AST']
PLANET_KEYS = [
    'MERCURY_ANGLE_DEG', 'VENUS_ANGLE_DEG', 'EARTH_ANGLE_DEG', 'MARS_ANGLE_DEG',
    'JUPITER_ANGLE_DEG', 'SATURN_ANGLE_DEG', 'URANUS_ANGLE_DEG', 'NEPTUNE_ANGLE_DEG'
]


def load_config(filepath: str = 'gemini.conf') -> Dict[str, float]:
    """Loads configuration dictionary from INI-style file or fallback."""
    cfg = FALLBACK_CONFIG.copy()
    if os.path.exists(filepath):
        parser = configparser.ConfigParser()
        parser.read(filepath)
        for section in parser.sections():
            for key, val in parser.items(section):
                key_upper = key.upper()
                if key_upper in cfg:
                    try:
                        cfg[key_upper] = float(val)
                    except ValueError:
                        pass
    else:
        save_config(cfg, filepath)
    return cfg


def save_config(cfg: Dict[str, float], filepath: str = 'gemini.conf') -> None:
    """Saves configuration dictionary to INI-style file."""
    parser = configparser.ConfigParser()
    parser['Asteroid'] = {k: str(cfg.get(k, FALLBACK_CONFIG[k])) for k in ASTEROID_KEYS}
    parser['Planets'] = {k: str(cfg.get(k, FALLBACK_CONFIG[k])) for k in PLANET_KEYS}
    with open(filepath, 'w') as f:
        parser.write(f)


DEFAULT_CONFIG = load_config('gemini.conf')


def start_screen() -> dict[str, float] | None:
    from matplotlib.widgets import TextBox

    fig_si, ax_si = plt.subplots(figsize=(9.5, 6.5))
    fig_si.patch.set_facecolor('#0f111a')
    ax_si.set_facecolor('#0f111a')
    ax_si.set_axis_off()
    ax_si.set_title('3-Body Simulator Initial Configuration', color='white', fontsize=13, pad=15, weight='bold')

    ax_si.text(0.22, 0.90, 'Asteroid Parameters', transform=ax_si.transAxes, color='#4cc9f0', fontsize=11, ha='center', weight='bold')
    ax_si.text(0.72, 0.90, 'Planet Orbit Angles (°)', transform=ax_si.transAxes, color='#f72585', fontsize=11, ha='center', weight='bold')

    text_boxes = {}

    ast_labels = [
        ('AST_X', 'X Pos (AU):'),
        ('AST_Y', 'Y Pos (AU):'),
        ('AST_VX', 'Vx (AU/yr):'),
        ('AST_VY', 'Vy (AU/yr):'),
        ('M_AST', 'Mass (solar):')
    ]

    planet_labels = [
        ('MERCURY_ANGLE_DEG', 'Mercury Angle:'),
        ('VENUS_ANGLE_DEG', 'Venus Angle:'),
        ('EARTH_ANGLE_DEG', 'Earth Angle:'),
        ('MARS_ANGLE_DEG', 'Mars Angle:'),
        ('JUPITER_ANGLE_DEG', 'Jupiter Angle:'),
        ('SATURN_ANGLE_DEG', 'Saturn Angle:'),
        ('URANUS_ANGLE_DEG', 'Uranus Angle:'),
        ('NEPTUNE_ANGLE_DEG', 'Neptune Angle:')
    ]

    # Asteroid parameter inputs (Left column)
    for i, (key, label) in enumerate(ast_labels):
        y_pos = 0.78 - i * 0.11
        axbox = fig_si.add_axes([0.25, y_pos, 0.16, 0.055])
        tb = TextBox(axbox, label, initial=str(DEFAULT_CONFIG.get(key, '')))
        tb.label.set_color('white')
        tb.label.set_fontsize(9)
        text_boxes[key] = tb

    # Planet angle parameter inputs (Right column)
    for i, (key, label) in enumerate(planet_labels):
        y_pos = 0.78 - i * 0.085
        axbox = fig_si.add_axes([0.76, y_pos, 0.15, 0.05])
        tb = TextBox(axbox, label, initial=str(DEFAULT_CONFIG.get(key, '')))
        tb.label.set_color('white')
        tb.label.set_fontsize(9)
        text_boxes[key] = tb

    orbit_preview_text = ax_si.text(
        0.25, 0.18, '', transform=ax_si.transAxes, color='white',
        fontsize=10, ha='left', va='center', weight='bold',
        bbox=dict(facecolor='#141726', alpha=0.9, edgecolor='#2c3047', pad=6)
    )

    def update_orbit_preview(*args: Any) -> None:
        try:
            x = float(text_boxes['AST_X'].text)
            y = float(text_boxes['AST_Y'].text)
            vx = float(text_boxes['AST_VX'].text)
            vy = float(text_boxes['AST_VY'].text)
            name, color, ecc = classify_orbit(x, y, vx, vy)
            orbit_preview_text.set_text(f"Initial Orbit: {name} (e = {ecc:.2f})")
            orbit_preview_text.set_color(color)
        except Exception:
            orbit_preview_text.set_text("Initial Orbit: Custom")
            orbit_preview_text.set_color('white')
        fig_si.canvas.draw_idle()

    for k in ('AST_X', 'AST_Y', 'AST_VX', 'AST_VY'):
        if k in text_boxes:
            text_boxes[k].on_submit(update_orbit_preview)

    update_orbit_preview()

    action = {'status': None}

    def on_start(event: Any) -> None:
        action['status'] = 'start'

    def on_quit(event: Any) -> None:
        action['status'] = 'quit'

    def on_close(event: Any) -> None:
        if action['status'] is None:
            action['status'] = 'quit'

    fig_si.canvas.mpl_connect('close_event', on_close)

    # Bottom control buttons
    quit_ax = fig_si.add_axes([0.10, 0.04, 0.16, 0.07])
    quit_btn = Button(quit_ax, 'Quit', color='#c62828', hovercolor='#d32f2f')
    quit_btn.label.set_color('white')
    quit_btn.label.set_fontsize(10)
    quit_btn.label.set_weight('bold')
    quit_btn.on_clicked(on_quit)

    align_ax = fig_si.add_axes([0.31, 0.04, 0.32, 0.07])
    align_btn = Button(align_ax, '⚡ Auto-Align Planets', color='#5c6bc0', hovercolor='#7986cb')
    align_btn.label.set_color('white')
    align_btn.label.set_fontsize(10)
    align_btn.label.set_weight('bold')

    def on_align(event: Any) -> None:
        try:
            ax_val = float(text_boxes['AST_X'].text)
            ay_val = float(text_boxes['AST_Y'].text)
            avx_val = float(text_boxes['AST_VX'].text)
            avy_val = float(text_boxes['AST_VY'].text)
            new_angles = calculate_aligned_angles(ax_val, ay_val, avx_val, avy_val)
            for k, val in new_angles.items():
                if k in text_boxes:
                    text_boxes[k].set_val(f"{val:.2f}")
            fig_si.canvas.draw_idle()
        except Exception as err:
            logging.error(f"Auto-alignment error: {err}")

    align_btn.on_clicked(on_align)

    start_ax = fig_si.add_axes([0.68, 0.04, 0.24, 0.07])
    start_btn = Button(start_ax, 'Start Simulation', color='#2e7d32', hovercolor='#388e3c')
    start_btn.label.set_color('white')
    start_btn.label.set_fontsize(10)
    start_btn.label.set_weight('bold')
    start_btn.on_clicked(on_start)

    while action['status'] is None:
        plt.pause(0.05)

    if action['status'] == 'quit':
        plt.close(fig_si)
        return None

    cfg = DEFAULT_CONFIG.copy()
    for k, tb in text_boxes.items():
        try:
            cfg[k] = float(tb.text)
        except Exception:
            cfg[k] = DEFAULT_CONFIG[k]

    save_config(cfg)
    plt.close(fig_si)
    return cfg


def run_simulation(cfg: dict, verbose: bool = False) -> str:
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

    # Hybrid trajectory storage (starts with initial 100-year chunk)
    CHUNK_YEARS = 100.0
    CHUNK_STEPS = 2000
    dt = CHUNK_YEARS / CHUNK_STEPS

    t_history: List[float] = list(np.linspace(0, CHUNK_YEARS, CHUNK_STEPS))

    if verbose:
        logging.info("Starting initial solver (0 - 100 yr)")

    sol_y: np.ndarray = solve_ivp(n_body_derivs, (0, CHUNK_YEARS), state0, t_eval=t_history, rtol=1e-8).y

    if verbose:
        logging.info("Initial solver finished")

    def extend_trajectory_chunk() -> None:
        nonlocal sol_y, t_history
        t_start = t_history[-1]
        t_end = t_start + CHUNK_YEARS
        t_eval_chunk = list(np.linspace(t_start + dt, t_end, CHUNK_STEPS))
        last_state = sol_y[:, -1]
        if verbose:
            logging.info(f"Extending solver dynamically ({t_start:.1f} - {t_end:.1f} yr)")
        new_sol = solve_ivp(n_body_derivs, (t_start, t_end), last_state, t_eval=t_eval_chunk, rtol=1e-8)
        sol_y = np.hstack((sol_y, new_sol.y))
        t_history.extend(t_eval_chunk)

    # Animation setup
    fig = plt.figure(figsize=(10, 7.5))
    fig.patch.set_facecolor('#0f111a')

    # Dedicated Left Sidebar Panel for HUD and Legend Key
    side_ax = fig.add_axes([0.02, 0.18, 0.24, 0.78])
    side_ax.set_facecolor('#0b0c16')
    side_ax.spines['left'].set_color('#2c3047')
    side_ax.spines['right'].set_color('#2c3047')
    side_ax.spines['top'].set_color('#2c3047')
    side_ax.spines['bottom'].set_color('#2c3047')
    side_ax.set_xticks([])
    side_ax.set_yticks([])

    # Main Simulation Viewport (Completely unobstructed by HUD/Legend)
    ax = fig.add_axes([0.28, 0.18, 0.70, 0.78])
    ax.set_facecolor('#020210')
    ax.set_xlim(-35, 35); ax.set_ylim(-35, 35); ax.set_aspect('equal')
    ax.plot(0, 0, 'yo', markersize=10)

    # Planetary orbit guide lines
    planet_radii_colors = [
        (0.387, '#cccc99'), (0.72, '#f5deb3'), (1.0, '#00e5ff'),
        (1.5, '#ff6600'), (5.2, '#66bb6a'), (9.5, '#42a5f5'),
        (19.2, '#00ccff'), (30.1, '#4169e1')
    ]
    theta = np.linspace(0, 2 * np.pi, 300)
    for r_orbit, orb_color in planet_radii_colors:
        ax.plot(r_orbit * np.cos(theta), r_orbit * np.sin(theta), '--', color=orb_color, lw=0.6, alpha=0.25)

    ast_line, = ax.plot([], [], 'r-', lw=0.8, alpha=0.5)
    ast_dot, = ax.plot([], [], 'ro', markersize=4)
    mercury_dot, = ax.plot([], [], 'o', color='#cccc99', markersize=3)
    venus_dot, = ax.plot([], [], 'o', color='#f5deb3', markersize=4)
    earth_dot, = ax.plot([], [], 'co', markersize=4)
    mars_dot, = ax.plot([], [], 'o', color='#ff6600', markersize=4)
    jup_dot, = ax.plot([], [], 'go', markersize=7)
    sat_dot, = ax.plot([], [], 'bo', markersize=6)
    uranus_dot, = ax.plot([], [], 'o', color='#00ccff', markersize=5)
    neptune_dot, = ax.plot([], [], 'o', color='#4169e1', markersize=5)

    planet_dots = [
        mercury_dot, venus_dot, earth_dot, mars_dot,
        jup_dot, sat_dot, uranus_dot, neptune_dot
    ]

    # Sidebar HUD Text Elements
    side_ax.text(0.5, 0.96, 'SIMULATION HUD', color='#4cc9f0', fontsize=9.5, weight='bold', ha='center')
    angle_text = side_ax.text(0.05, 0.90, '', color='#cccccc', fontsize=8)
    year_text = side_ax.text(0.05, 0.83, '', color='white', fontsize=9, weight='bold')
    orbit_text = side_ax.text(0.05, 0.76, '', color='white', fontsize=9)
    orbit_type_text = side_ax.text(0.05, 0.69, '', color='white', fontsize=9.5, weight='bold')

    # Legend Key Elements in Sidebar
    legend_elements = [
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='yellow', markersize=8, label='Sun (1.0 M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=4, label=f'Asteroid ({M_AST:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#cccc99', markersize=3, label=f'Mercury ({M_MERC:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#f5deb3', markersize=4, label=f'Venus ({M_VENUS:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='cyan', markersize=4, label=f'Earth ({M_EARTH:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#ff6600', markersize=4, label=f'Mars ({M_MARS:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#66bb6a', markersize=7, label=f'Jupiter ({M_JUP:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#42a5f5', markersize=6, label=f'Saturn ({M_SAT:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#00ccff', markersize=5, label=f'Uranus ({M_URANUS:g} M☉)', linestyle='None'),
        mlines.Line2D([0], [0], marker='o', color='w', markerfacecolor='#4169e1', markersize=5, label=f'Neptune ({M_NEPTUNE:g} M☉)', linestyle='None'),
    ]

    leg = side_ax.legend(
        handles=legend_elements,
        loc='lower center',
        bbox_to_anchor=(0.5, 0.01),
        frameon=False,
        fontsize=7.5,
        title='Bodies & Masses',
        title_fontsize=8.5,
        labelspacing=0.45
    )
    leg.get_title().set_color('white')
    leg.get_title().set_weight('bold')
    for text in leg.get_texts():
        text.set_color('white')

    frame_step = {'value': 1}
    cam_mode = {'value': 'sun'}
    sim_action = {'status': 'quit'}

    dec10_ax = fig.add_axes((0.05, 0.05, 0.08, 0.04))
    dec10_button = Button(dec10_ax, '-10', color='#666666', hovercolor='#999999')
    dec1_ax = fig.add_axes((0.14, 0.05, 0.08, 0.04))
    dec1_button = Button(dec1_ax, '-1', color='#666666', hovercolor='#999999')
    pause_ax = fig.add_axes((0.23, 0.05, 0.10, 0.04))
    pause_button = Button(pause_ax, 'Pause', color='#888888', hovercolor='#bbbbbb')
    inc1_ax = fig.add_axes((0.34, 0.05, 0.08, 0.04))
    inc1_button = Button(inc1_ax, '+1', color='#666666', hovercolor='#999999')
    inc10_ax = fig.add_axes((0.43, 0.05, 0.08, 0.04))
    inc10_button = Button(inc10_ax, '+10', color='#666666', hovercolor='#999999')
    is_paused = {'value': False}

    cam_ax = fig.add_axes((0.53, 0.05, 0.20, 0.04))
    cam_button = Button(cam_ax, 'Cam: Sun Center', color='#33374c', hovercolor='#484e6c')
    cam_button.label.set_color('white')
    cam_button.label.set_fontsize(9)

    rate_text = fig.text(0.5, 0.015, '', color='white', fontsize=9, ha='center', bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))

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

    def on_cam_clicked(event: Any) -> None:
        if cam_mode['value'] == 'sun':
            cam_mode['value'] = 'asteroid'
            cam_button.label.set_text('Cam: Asteroid Center')
        elif cam_mode['value'] == 'asteroid':
            cam_mode['value'] = 'midpoint'
            cam_button.label.set_text('Cam: Midpoint')
        else:
            cam_mode['value'] = 'sun'
            cam_button.label.set_text('Cam: Sun Center')

    back_sim_ax = fig.add_axes((0.75, 0.05, 0.10, 0.04))
    back_sim_button = Button(back_sim_ax, '◀ Back', color='#3f51b5', hovercolor='#5c6bc0')
    back_sim_button.label.set_color('white')
    back_sim_button.label.set_weight('bold')

    def on_back_sim_clicked(event: Any) -> None:
        sim_action['status'] = 'back'
        plt.close(fig)

    quit_sim_ax = fig.add_axes((0.86, 0.05, 0.10, 0.04))
    quit_sim_button = Button(quit_sim_ax, 'Quit', color='#c62828', hovercolor='#d32f2f')
    quit_sim_button.label.set_color('white')
    quit_sim_button.label.set_weight('bold')

    def on_quit_sim_clicked(event: Any) -> None:
        sim_action['status'] = 'quit'
        plt.close(fig)

    def safe_event(func: Any) -> Any:
        def wrapper(event: Any) -> None:
            try:
                func(event)
            except Exception:
                pass
        return wrapper

    dec10_button.on_clicked(safe_event(on_dec10_clicked))
    dec1_button.on_clicked(safe_event(on_dec1_clicked))
    inc1_button.on_clicked(safe_event(on_inc1_clicked))
    inc10_button.on_clicked(safe_event(on_inc10_clicked))
    pause_button.on_clicked(safe_event(on_pause_clicked))
    cam_button.on_clicked(safe_event(on_cam_clicked))
    back_sim_button.on_clicked(safe_event(on_back_sim_clicked))
    quit_sim_button.on_clicked(safe_event(on_quit_sim_clicked))

    def update(i: int):
        ast_x = sol_y[0, i]
        ast_y = sol_y[1, i]
        ast_vx = sol_y[2, i]
        ast_vy = sol_y[3, i]

        ast_line.set_data(sol_y[0, :i], sol_y[1, :i])
        ast_dot.set_data([ast_x], [ast_y])

        for p_idx, dot in enumerate(planet_dots):
            ix = 4 * (p_idx + 1)
            dot.set_data([sol_y[ix, i]], [sol_y[ix + 1, i]])

        dist = np.sqrt(ast_x**2 + ast_y**2)

        if cam_mode['value'] == 'sun':
            view_span = float(np.clip(max(35.0, dist * 1.15), 35.0, 150.0))
            ax.set_xlim(-view_span, view_span)
            ax.set_ylim(-view_span, view_span)
        elif cam_mode['value'] == 'asteroid':
            center_x = ast_x
            center_y = ast_y
            view_half_span = float(np.clip(dist * 1.25 + 3.0, 10.0, 150.0))
            ax.set_xlim(center_x - view_half_span, center_x + view_half_span)
            ax.set_ylim(center_y - view_half_span, center_y + view_half_span)
        else:
            center_x = ast_x / 2.0
            center_y = ast_y / 2.0
            view_half_span = float(np.clip(dist / 2.0 * 1.4 + 2.0, 5.0, 150.0))
            ax.set_xlim(center_x - view_half_span, center_x + view_half_span)
            ax.set_ylim(center_y - view_half_span, center_y + view_half_span)

        if frame_step['value'] == 0:
            is_paused['value'] = True
            pause_button.label.set_text('Play')

        orb_name, orb_color, ecc = classify_orbit(ast_x, ast_y, ast_vx, ast_vy)

        year_text.set_text(f"Time: {t_history[i]:.1f} yr")
        orbit_text.set_text(f"Ast Dist: {dist:.2f} AU")
        orbit_type_text.set_text(f"Orbit: {orb_name} (e = {ecc:.2f})")
        orbit_type_text.set_color(orb_color)

        angle_text.set_text(f"Bodies: 9 | dt: {dt:.3f} yr")
        rate_text.set_text(f"Rate: {frame_step['value']} steps/frame")

        return (ast_line, ast_dot, *planet_dots, year_text, orbit_text, orbit_type_text, angle_text, rate_text)

    def frame_generator() -> Generator[int, None, None]:
        idx = 0
        while True:
            yield idx
            if not is_paused['value']:
                idx += frame_step['value']
                # Dynamically extend trajectory buffer if approaching the end
                while frame_step['value'] > 0 and idx >= len(t_history) - 300:
                    extend_trajectory_chunk()

                if idx >= len(t_history):
                    idx = len(t_history) - 1
                elif idx < 0:
                    idx = 0
                    frame_step['value'] = 1

    ani = FuncAnimation(fig, update, frames=frame_generator(), interval=10, blit=False, cache_frame_data=False)
    ax.axis('off')
    plt.show()

    return sim_action['status']

