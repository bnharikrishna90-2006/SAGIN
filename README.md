# SAGIN
"""
================================================================================
 AUTONOMOUS MULTI-UAV SELF-HEALING NETWORK — REAL-TIME PYTHON SIMULATION
================================================================================

This is a Python port of the 3D web demo, rebuilt as a live, interactive
matplotlib simulation so you can RUN it, PAUSE it whenever you want to
explain a stage, adjust speed, and manually inject an attack on any UAV.

WHAT IT SHOWS
--------------
Three UAVs patrol around a ground station. Every ~25 seconds (one "cycle")
one UAV is chosen as the target and the detection -> decision -> healing
pipeline plays out:

    Patrol -> Anomaly Detected -> Link Quality Engine -> K-Means Clustering
    -> XGBoost Classifier -> Attack Probability -> Risk Engine
    -> PPO Agent (policy decision) -> Action (Reroute / Change Link / Isolate)
    -> ASCP (adaptive control validation) -> Recovery Check -> Cooldown

The left panel lights up each pipeline stage as it becomes active/complete.
The right panel shows live telemetry per UAV (RSSI, BER, packet loss,
latency, battery, attack probability) and a rolling event log.

HOW TO RUN
----------
    pip install matplotlib numpy
    python uav_swarm_simulation.py

CONTROLS
--------
    - "PAUSE / RESUME" button, or press SPACEBAR -> freezes the whole
      simulation (motion + pipeline) so you can explain what's on screen.
    - "RESET" button -> restarts the simulation from a clean patrol state.
    - Speed slider -> 0.25x to 3x simulation speed.
    - "INJECT ATTACK" buttons -> force an attack scenario on a specific UAV
      immediately, instead of waiting for its turn in the rotation.

This is a self-contained teaching / demo tool: no network calls, no GPU,
just numpy + matplotlib.
================================================================================
"""

import math
import time
from collections import deque

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.widgets import Button, Slider
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

# ==============================================================================
# 1. CONFIGURATION — timings, labels, colors (mirrors the original web demo)
# ==============================================================================

UAV_NAMES = ['UAV01', 'UAV02', 'UAV03']
ACTION_TYPES = ['reroute', 'changelink', 'isolate']
ACTION_LABELS = ['REROUTE', 'CHANGE LINK', 'ISOLATE']

# Order used to decide which pipeline stages are "already done" vs "active"
# vs "not yet reached" relative to the current phase.
MASTER_ORDER = ['patrol', 'anomaly', 'linkquality', 'kmeans', 'xgboost',
                'attackprob', 'riskengine', 'ppo', 'action', 'ascp',
                'recovery', 'cooldown']

# Each phase's [start, end) window inside one 25-second cycle.
PHASES = [
    {'id': 'patrol',      'start': 0.0,  'end': 3.0},
    {'id': 'anomaly',     'start': 3.0,  'end': 5.0},
    {'id': 'linkquality', 'start': 5.0,  'end': 6.5},
    {'id': 'kmeans',      'start': 6.5,  'end': 8.0},
    {'id': 'xgboost',     'start': 8.0,  'end': 9.5},
    {'id': 'attackprob',  'start': 9.5,  'end': 11.0},
    {'id': 'riskengine',  'start': 11.0, 'end': 12.5},
    {'id': 'ppo',         'start': 12.5, 'end': 14.5},
    {'id': 'action',      'start': 14.5, 'end': 17.5},
    {'id': 'ascp',        'start': 17.5, 'end': 19.0},
    {'id': 'recovery',    'start': 19.0, 'end': 21.0},
    {'id': 'cooldown',    'start': 21.0, 'end': 25.0},
]
CYCLE_LENGTH = 25.0

PHASE_LABELS = {
    'patrol': 'STANDBY / PATROL', 'anomaly': 'ANOMALY DETECTED',
    'linkquality': 'LINK QUALITY ENGINE', 'kmeans': 'K-MEANS CLUSTERING',
    'xgboost': 'XGBOOST INFERENCE', 'attackprob': 'ATTACK PROBABILITY UP',
    'riskengine': 'RISK ASSESSMENT', 'ppo': 'PPO POLICY DECISION',
    'action': 'EXECUTING ACTION', 'ascp': 'ASCP VALIDATING',
    'recovery': 'RECOVERY CHECK', 'cooldown': 'LINK RESTORED',
}

# (row_id, display label, phase_key) for the detection/inference pipeline
PIPELINE_STAGES = [
    ('hub',         'Network Data - RSSI/BER Monitor', 'anomaly'),
    ('linkquality', 'Link Quality Engine',              'linkquality'),
    ('kmeans',      'K-Means Clustering',               'kmeans'),
    ('xgboost',     'XGBoost Classifier',               'xgboost'),
    ('attackprob',  'Attack Probability',               'attackprob'),
    ('riskengine',  'Risk Engine',                      'riskengine'),
    ('ppo',         'PPO Agent - Policy Decision',      'ppo'),
]
POST_STAGES = [
    ('ascp',     'ASCP - Adaptive Control', 'ascp'),
    ('recovery', 'Recovery Check',          'recovery'),
]

COLOR_CYAN    = '#38bdf8'
COLOR_AMBER   = '#f59e0b'
COLOR_RED     = '#ef4444'
COLOR_GREEN   = '#22c55e'
COLOR_PURPLE  = '#8b5cf6'
COLOR_BLUE2   = '#2563eb'
COLOR_INDIGO  = '#7c3aed'
COLOR_DIM     = '#3c4a5c'
COLOR_BG      = '#050912'
COLOR_PANEL   = '#0a101c'
COLOR_TEXT    = '#dce6f2'
COLOR_TEXTDIM = '#7f93a8'

ACTION_COLORS = {'reroute': COLOR_RED, 'changelink': COLOR_BLUE2, 'isolate': COLOR_INDIGO}

PATROL_RADIUS = 4.3
GS_POS = np.array([0.0, 0.0])  # ground station / hub position


def get_phase(t):
    for p in PHASES:
        if p['start'] <= t < p['end']:
            return p
    return PHASES[0]


def phase_halo_color(phase_id):
    if phase_id in ('anomaly', 'linkquality', 'kmeans', 'xgboost'):
        return COLOR_AMBER
    if phase_id in ('attackprob', 'riskengine', 'ppo', 'action'):
        return COLOR_RED
    if phase_id == 'ascp':
        return COLOR_AMBER
    if phase_id == 'recovery':
        return COLOR_GREEN
    return COLOR_CYAN


# ==============================================================================
# 2. UAV STATE
# ==============================================================================

def make_uav(i):
    return {
        'id': i,
        'name': UAV_NAMES[i],
        'angle_offset': (i / 3.0) * 2 * math.pi,
        'pos': np.array([0.0, 0.0]),
        'telemetry': {
            'rssi': -58.0, 'ber': 0.02, 'loss': 0.4, 'latency': 22.0,
            'battery': 87.0, 'attack_prob': 2.0, 'status': 'HEALTHY',
        },
    }


def update_telemetry(u, phase_id, is_target, dt):
    """Ease telemetry values toward a stress-dependent target (same curve
    shape as the original demo): the target UAV's link degrades sharply
    during the attack-probability / risk / PPO / action phases."""
    t = u['telemetry']
    stress = 0.0
    if is_target:
        if phase_id in ('anomaly', 'linkquality', 'kmeans', 'xgboost'):
            stress = 0.5
        elif phase_id in ('attackprob', 'riskengine', 'ppo', 'action'):
            stress = 1.0
        elif phase_id == 'ascp':
            stress = 0.5
        else:
            stress = 0.0

    target_rssi = -58 - stress * 22
    target_ber = 0.02 + stress * 1.4
    target_loss = 0.4 + stress * 9
    target_lat = 22 + stress * 70
    target_threat = 2 + stress * 91

    ease = min(1.0, dt * 1.6)
    t['rssi'] += (target_rssi - t['rssi']) * ease
    t['ber'] += (target_ber - t['ber']) * ease
    t['loss'] += (target_loss - t['loss']) * ease
    t['latency'] += (target_lat - t['latency']) * ease
    t['attack_prob'] += (target_threat - t['attack_prob']) * ease
    t['battery'] -= dt * 0.06
    if t['battery'] < 20:
        t['battery'] = 92.0
    t['status'] = 'ATTACK' if stress > 0.75 else ('ANOMALY' if stress > 0.25 else 'HEALTHY')


# ==============================================================================
# 3. SIMULATION STATE
# ==============================================================================

class SimState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.running = True
        self.speed = 1.0
        self.cycle_elapsed = 0.0
        self.clock_time = 0.0
        self.run_count = 0
        self.target_idx = 0
        self.current_action_idx = 0
        self.last_phase_id = None
        self.manual_trigger = None
        self.event_log = deque(maxlen=9)
        for u in uavs:
            u['telemetry'].update({
                'rssi': -58.0, 'ber': 0.02, 'loss': 0.4, 'latency': 22.0,
                'battery': 87.0, 'attack_prob': 2.0, 'status': 'HEALTHY',
            })
        self.log('System initialized - patrol formation nominal.')

    def log(self, text, hi=False):
        ts = time.strftime('%H:%M:%S')
        self.event_log.appendleft((ts, text, hi))


uavs = [make_uav(i) for i in range(3)]
sim = SimState()


# ==============================================================================
# 4. FIGURE / AXES LAYOUT
# ==============================================================================

plt.rcParams['font.family'] = 'monospace'

fig = plt.figure(figsize=(16, 9), facecolor=COLOR_BG)
fig.canvas.manager.set_window_title('Multi-UAV Self-Healing Network - Simulation')

gs = fig.add_gridspec(nrows=12, ncols=12,
                       left=0.02, right=0.985, top=0.93, bottom=0.16,
                       hspace=0.15, wspace=0.25)

ax_status = fig.add_subplot(gs[0, :])
ax_pipeline = fig.add_subplot(gs[1:11, 0:3])
ax_main = fig.add_subplot(gs[1:11, 3:9])
ax_telemetry = fig.add_subplot(gs[1:7, 9:12])
ax_log = fig.add_subplot(gs[7:11, 9:12])

for ax in (ax_status, ax_pipeline, ax_main, ax_telemetry, ax_log):
    ax.set_facecolor(COLOR_PANEL)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#1c2735')

fig.suptitle('MULTI-UAV SELF-HEALING NETWORK  ·  reinforcement-learned resilience (Python real-time sim)',
             color=COLOR_TEXT, fontsize=12, fontweight='bold', x=0.02, ha='left')

# ---- main orbit view static background -------------------------------------
ax_main.set_xlim(-6.5, 6.5)
ax_main.set_ylim(-6.5, 6.5)
ax_main.set_aspect('equal')
for r in (2.0, 3.5, 5.2):
    ax_main.add_patch(mpatches.Circle(GS_POS, r, fill=False,
                                       edgecolor='#1c4060', linewidth=1, alpha=0.5))
ax_main.plot(*GS_POS, marker='s', markersize=16, color='#101a28',
             markeredgecolor=COLOR_CYAN, markeredgewidth=1.5, zorder=5)
ax_main.text(0, -0.65, 'GROUND STATION', color=COLOR_TEXTDIM, fontsize=8,
             ha='center', fontweight='bold')

# dynamic artists on the main view (created once, updated every frame)
link_lines = [ax_main.plot([], [], color=COLOR_CYAN, lw=1.4, alpha=0.8, zorder=3)[0] for _ in uavs]
relay_lines = [ax_main.plot([], [], color=COLOR_RED, lw=1.4, alpha=0.9, zorder=3, linestyle='--')[0] for _ in uavs]
uav_dots = [ax_main.plot([], [], marker='o', markersize=13, zorder=6)[0] for _ in uavs]
uav_halos = [mpatches.Circle((0, 0), 0.42, fill=False, lw=2.2, zorder=6, alpha=0.9) for _ in uavs]
for h in uav_halos:
    ax_main.add_patch(h)
uav_domes = [mpatches.Circle((0, 0), 0.55, fill=True, color=COLOR_RED, alpha=0.0, zorder=4) for _ in uavs]
for d in uav_domes:
    ax_main.add_patch(d)
uav_labels = [ax_main.text(0, 0, name, color='#cfe6ff', fontsize=8.5, fontweight='bold',
                            ha='center', va='bottom', zorder=7) for name in UAV_NAMES]

# ==============================================================================
# 5. STATIC-TEXT PANEL RENDERERS (redraw each frame - cheap, panels are small)
# ==============================================================================

def stage_level(phase_key, current_phase_id):
    """0 = not reached, 1 = done, 2 = active."""
    cur = MASTER_ORDER.index(current_phase_id)
    order = MASTER_ORDER.index(phase_key)
    if order < cur:
        return 1
    if order == cur:
        return 2
    return 0


def draw_pipeline_panel(phase_id, action_idx):
    ax_pipeline.cla()
    ax_pipeline.set_facecolor(COLOR_PANEL)
    ax_pipeline.set_xticks([]); ax_pipeline.set_yticks([])
    ax_pipeline.set_xlim(0, 1); ax_pipeline.set_ylim(0, 1)
    for spine in ax_pipeline.spines.values():
        spine.set_color('#1c2735')

    ax_pipeline.text(0.03, 0.985, 'DETECTION & INFERENCE PIPELINE',
                      color=COLOR_TEXTDIM, fontsize=8.5, fontweight='bold', va='top')

    rows = list(PIPELINE_STAGES)
    n_rows = len(rows) + 1 + 3 + 1 + len(POST_STAGES)  # + branch label + 3 actions + spacer
    y = 0.93
    step = 0.083

    def draw_row(label, level, y, color=COLOR_CYAN, small=False):
        chip_color = color if level > 0 else COLOR_DIM
        alpha = 1.0 if level == 2 else (0.75 if level == 1 else 0.5)
        weight = 'bold' if level == 2 else 'normal'
        if level == 2:
            ax_pipeline.add_patch(mpatches.FancyBboxPatch(
                (0.02, y - 0.028), 0.96, 0.062, boxstyle='round,pad=0.004',
                linewidth=1.2, edgecolor=color, facecolor=(1, 1, 1, 0.04)))
        ax_pipeline.add_patch(mpatches.Circle((0.055, y), 0.014, color=chip_color, alpha=alpha))
        fsize = 8.6 if not small else 8.0
        ax_pipeline.text(0.095, y, label, color=(COLOR_TEXT if level else COLOR_TEXTDIM),
                          fontsize=fsize, va='center', fontweight=weight, alpha=(1.0 if level else 0.85))

    if phase_id in ('patrol', 'cooldown'):
        for stage_id, label, key in rows:
            draw_row(label, 0, y); y -= step
    else:
        for stage_id, label, key in rows:
            lvl = stage_level(key, phase_id)
            draw_row(label, lvl, y); y -= step

    y -= 0.02
    ax_pipeline.plot([0.02, 0.98], [y + 0.045, y + 0.045], color='#1c2735', lw=1)
    y -= 0.02
    ax_pipeline.text(0.03, y, 'SELF-HEALING ACTION', color=COLOR_TEXTDIM,
                      fontsize=8.5, fontweight='bold', va='top')
    y -= 0.06

    # three action boxes side by side
    box_w = 0.30
    xs = [0.03, 0.03 + box_w + 0.02, 0.03 + 2 * (box_w + 0.02)]
    for i, (label, color) in enumerate(zip(ACTION_LABELS, [COLOR_RED, COLOR_BLUE2, COLOR_INDIGO])):
        active = (phase_id == 'action' and i == action_idx)
        done = (phase_id in ('ascp', 'recovery') and i == action_idx)
        face = (1, 1, 1, 0.06) if active else (1, 1, 1, 0.0)
        edge = color if (active or done) else COLOR_DIM
        ax_pipeline.add_patch(mpatches.FancyBboxPatch(
            (xs[i], y - 0.05), box_w, 0.075, boxstyle='round,pad=0.005',
            linewidth=1.4 if active else 1.0, edgecolor=edge, facecolor=face))
        ax_pipeline.text(xs[i] + box_w / 2, y - 0.013, label,
                          color=(color if (active or done) else COLOR_TEXTDIM),
                          fontsize=7.3, ha='center', fontweight='bold' if active else 'normal')
    y -= 0.11

    if phase_id in ('patrol', 'cooldown'):
        for stage_id, label, key in POST_STAGES:
            draw_row(label, 0, y); y -= step
    else:
        for stage_id, label, key in POST_STAGES:
            lvl = stage_level(key, phase_id)
            draw_row(label, lvl, y); y -= step


def draw_telemetry_panel():
    ax_telemetry.cla()
    ax_telemetry.set_facecolor(COLOR_PANEL)
    ax_telemetry.set_xticks([]); ax_telemetry.set_yticks([])
    ax_telemetry.set_xlim(0, 1); ax_telemetry.set_ylim(0, 1)
    for spine in ax_telemetry.spines.values():
        spine.set_color('#1c2735')

    ax_telemetry.text(0.04, 0.97, 'UAV TELEMETRY', color=COLOR_TEXTDIM,
                       fontsize=8.5, fontweight='bold', va='top')

    card_h = 0.30
    y0 = 0.90
    status_color = {'HEALTHY': COLOR_GREEN, 'ANOMALY': COLOR_AMBER, 'ATTACK': COLOR_RED}
    for i, u in enumerate(uavs):
        t = u['telemetry']
        top = y0 - i * (card_h + 0.02)
        c = status_color[t['status']]
        ax_telemetry.add_patch(mpatches.FancyBboxPatch(
            (0.03, top - card_h), 0.94, card_h, boxstyle='round,pad=0.006',
            linewidth=1.3, edgecolor=c, facecolor=(1, 1, 1, 0.02)))
        ax_telemetry.text(0.07, top - 0.035, u['name'], color=COLOR_TEXT,
                           fontsize=9.5, fontweight='bold', va='top')
        ax_telemetry.text(0.93, top - 0.035, t['status'], color=c,
                           fontsize=7.5, fontweight='bold', va='top', ha='right')
        lines = [
            f"RSSI  {t['rssi']:.0f} dBm      BER   {t['ber']:.2f}%",
            f"LOSS  {t['loss']:.1f}%       LAT   {t['latency']:.0f} ms",
            f"BATT  {t['battery']:.0f}%       THREAT {t['attack_prob']:.0f}%",
        ]
        for j, line in enumerate(lines):
            ax_telemetry.text(0.07, top - 0.10 - j * 0.055, line, color=COLOR_TEXTDIM,
                               fontsize=7.6, va='top')
        # threat bar
        bar_w = 0.87 * min(1.0, t['attack_prob'] / 100.0)
        ax_telemetry.add_patch(mpatches.Rectangle((0.07, top - card_h + 0.025), 0.87, 0.02,
                                                    color='#1c2735'))
        ax_telemetry.add_patch(mpatches.Rectangle((0.07, top - card_h + 0.025), bar_w, 0.02,
                                                    color=c))


def draw_log_panel():
    ax_log.cla()
    ax_log.set_facecolor(COLOR_PANEL)
    ax_log.set_xticks([]); ax_log.set_yticks([])
    ax_log.set_xlim(0, 1); ax_log.set_ylim(0, 1)
    for spine in ax_log.spines.values():
        spine.set_color('#1c2735')
    ax_log.text(0.04, 0.97, 'SELF-HEALING LOG', color=COLOR_TEXTDIM,
                fontsize=8.5, fontweight='bold', va='top')
    y = 0.88
    for ts, text, hi in sim.event_log:
        color = COLOR_TEXT if hi else COLOR_TEXTDIM
        ax_log.text(0.04, y, ts, color='#3c4a5c', fontsize=6.6, va='top')
        ax_log.text(0.21, y, text, color=color, fontsize=6.9, va='top', wrap=True)
        y -= 0.095


def draw_status_bar(phase_id):
    ax_status.cla()
    ax_status.set_facecolor(COLOR_PANEL)
    ax_status.set_xticks([]); ax_status.set_yticks([])
    ax_status.set_xlim(0, 1); ax_status.set_ylim(0, 1)
    for spine in ax_status.spines.values():
        spine.set_color('#1c2735')

    action_txt = ACTION_LABELS[sim.current_action_idx] if phase_id in ('action', 'ascp', 'recovery') else '-'
    txt = (f"CYCLE {sim.run_count:>3}     TARGET {UAV_NAMES[sim.target_idx]}     "
           f"ACTION {action_txt}     SPEED {sim.speed:.2f}x     "
           f"{'RUNNING' if sim.running else 'PAUSED'}")
    ax_status.text(0.01, 0.5, txt, color=COLOR_TEXT, fontsize=9.5, va='center', fontweight='bold')

    pill_color = phase_halo_color(phase_id) if phase_id not in ('patrol', 'cooldown') else COLOR_CYAN
    ax_status.add_patch(mpatches.FancyBboxPatch(
        (0.80, 0.18), 0.19, 0.64, boxstyle='round,pad=0.01',
        linewidth=1.3, edgecolor=pill_color, facecolor=(1, 1, 1, 0.04)))
    ax_status.text(0.895, 0.5, PHASE_LABELS[phase_id], color=pill_color,
                    fontsize=8.3, va='center', ha='center', fontweight='bold')


# ==============================================================================
# 6. MAIN-VIEW UPDATE (UAV motion, links, halos, isolation dome)
# ==============================================================================

def update_main_view(phase_id, dt):
    is_action_phase = (phase_id == 'action')
    is_post_action = phase_id in ('ascp', 'recovery')
    action_type = ACTION_TYPES[sim.current_action_idx]

    for i, u in enumerate(uavs):
        ang = sim.clock_time * 0.35 + u['angle_offset']
        r = PATROL_RADIUS + 0.35 * math.sin(sim.clock_time * 0.4 + i)
        x = math.cos(ang) * r
        y = math.sin(ang) * r
        u['pos'] = np.array([x, y])

        uav_labels[i].set_position((x, y + 0.42))

        is_target = (i == sim.target_idx) and phase_id not in ('patrol', 'cooldown')
        halo_color = phase_halo_color(phase_id) if is_target else COLOR_CYAN
        uav_halos[i].center = (x, y)
        uav_halos[i].set_edgecolor(halo_color)
        uav_dots[i].set_data([x], [y])
        uav_dots[i].set_color(halo_color)

        show_isolation_dome = is_target and (action_type == 'isolate') and (is_action_phase or is_post_action)
        uav_domes[i].center = (x, y)
        uav_domes[i].set_alpha(0.35 if (is_action_phase and show_isolation_dome) else
                                (0.12 if (is_post_action and show_isolation_dome) else 0.0))

        if is_target and (is_action_phase or is_post_action):
            if action_type == 'isolate':
                link_lines[i].set_data([], [])
                relay_lines[i].set_data([], [])
            elif action_type == 'reroute':
                link_lines[i].set_data([], [])
                neighbor = uavs[(i + 1) % 3]['pos']
                path_x = [x, neighbor[0], GS_POS[0]]
                path_y = [y, neighbor[1], GS_POS[1]]
                relay_lines[i].set_data(path_x, path_y)
                relay_lines[i].set_color(COLOR_RED if is_action_phase else COLOR_GREEN)
            else:  # changelink
                relay_lines[i].set_data([], [])
                link_lines[i].set_data([x, GS_POS[0]], [y, GS_POS[1]])
                link_lines[i].set_color(COLOR_PURPLE if is_action_phase else COLOR_GREEN)
        else:
            relay_lines[i].set_data([], [])
            link_lines[i].set_data([x, GS_POS[0]], [y, GS_POS[1]])
            link_lines[i].set_color(halo_color if is_target else COLOR_CYAN)


# ==============================================================================
# 7. ANIMATION LOOP
# ==============================================================================

_last_wall = time.perf_counter()


def update(_frame):
    global _last_wall
    now = time.perf_counter()
    dt_wall = min(0.05, now - _last_wall)
    _last_wall = now

    dt = dt_wall * sim.speed if sim.running else 0.0

    if sim.manual_trigger is not None:
        sim.target_idx = sim.manual_trigger
        sim.current_action_idx = sim.run_count % 3
        # jump straight into the "anomaly just fired" moment
        sim.cycle_elapsed = PHASES[1]['start'] + 0.01
        sim.log(f"Manual attack injected on <{UAV_NAMES[sim.target_idx]}>.", True)
        sim.manual_trigger = None

    sim.clock_time += dt
    sim.cycle_elapsed += dt
    if sim.cycle_elapsed >= CYCLE_LENGTH:
        sim.cycle_elapsed -= CYCLE_LENGTH
        sim.run_count += 1
        sim.target_idx = sim.run_count % 3
        sim.current_action_idx = sim.run_count % 3

    ph = get_phase(sim.cycle_elapsed)
    phase_id = ph['id']

    if phase_id != sim.last_phase_id:
        sim.last_phase_id = phase_id
        name = UAV_NAMES[sim.target_idx]
        if phase_id == 'anomaly':
            sim.log(f"Elevated RSSI/BER variance flagged on {name}.")
        elif phase_id == 'attackprob':
            sim.log(f"XGBoost classifier raises attack probability for {name}.")
        elif phase_id == 'ppo':
            sim.log("Risk engine escalates - PPO agent computing policy.")
        elif phase_id == 'action':
            sim.log(f"PPO selects {ACTION_LABELS[sim.current_action_idx]} for {name}.", True)
        elif phase_id == 'ascp':
            sim.log("ASCP validating adaptive control response.")
        elif phase_id == 'recovery':
            sim.log("Recovery check passed - link integrity restored.", True)
        elif phase_id == 'cooldown':
            sim.log(f"{name} back to nominal patrol formation.")

    for i, u in enumerate(uavs):
        is_target = (i == sim.target_idx) and phase_id not in ('patrol', 'cooldown')
        update_telemetry(u, phase_id, is_target, dt)

    update_main_view(phase_id, dt)
    draw_pipeline_panel(phase_id, sim.current_action_idx)
    draw_telemetry_panel()
    draw_log_panel()
    draw_status_bar(phase_id)

    return []


ani = FuncAnimation(fig, update, interval=50, blit=False, cache_frame_data=False)


# ==============================================================================
# 8. CONTROLS (buttons + slider)
# ==============================================================================

ax_play = fig.add_axes([0.02, 0.045, 0.11, 0.05])
btn_play = Button(ax_play, 'PAUSE (space)', color='#0d1622', hovercolor='#16283d')
btn_play.label.set_color(COLOR_CYAN)
btn_play.label.set_fontsize(9)

ax_reset = fig.add_axes([0.145, 0.045, 0.09, 0.05])
btn_reset = Button(ax_reset, 'RESET', color='#0d1622', hovercolor='#16283d')
btn_reset.label.set_color(COLOR_TEXT)
btn_reset.label.set_fontsize(9)

ax_speed = fig.add_axes([0.29, 0.055, 0.18, 0.03])
sld_speed = Slider(ax_speed, 'SPEED', 0.25, 3.0, valinit=1.0, valstep=0.25,
                    color=COLOR_CYAN, initcolor='none')
sld_speed.label.set_color(COLOR_TEXTDIM)
sld_speed.label.set_fontsize(8)
sld_speed.valtext.set_color(COLOR_CYAN)

attack_axes = [fig.add_axes([0.52 + i * 0.09, 0.045, 0.08, 0.05]) for i in range(3)]
attack_buttons = []
for i, ax in enumerate(attack_axes):
    b = Button(ax, f'ATTACK {UAV_NAMES[i]}', color='#1a0e0e', hovercolor='#2c1414')
    b.label.set_color('#fca5a5')
    b.label.set_fontsize(7.6)
    attack_buttons.append(b)

fig.text(0.02, 0.105, 'CONTROLS', color=COLOR_TEXTDIM, fontsize=8, fontweight='bold')
fig.text(0.52, 0.105, 'INJECT ATTACK', color=COLOR_TEXTDIM, fontsize=8, fontweight='bold')

legend_elems = [
    Line2D([0], [0], color=COLOR_CYAN, lw=2, label='Healthy link'),
    Line2D([0], [0], color=COLOR_AMBER, lw=2, label='Anomaly'),
    Line2D([0], [0], color=COLOR_RED, lw=2, label='Attack confirmed'),
    Line2D([0], [0], color=COLOR_GREEN, lw=2, label='Recovered'),
]
fig.legend(handles=legend_elems, loc='lower right', ncol=4, frameon=False,
           bbox_to_anchor=(0.98, 0.01), labelcolor=COLOR_TEXTDIM, fontsize=8)


def on_play(_event):
    sim.running = not sim.running
    btn_play.label.set_text('RESUME (space)' if not sim.running else 'PAUSE (space)')


def on_reset(_event):
    sim.reset()
    global _last_wall
    _last_wall = time.perf_counter()
    btn_play.label.set_text('PAUSE (space)')


def on_speed(val):
    sim.speed = val


def make_attack_handler(idx):
    def handler(_event):
        sim.manual_trigger = idx
    return handler


def on_key(event):
    if event.key == ' ':
        on_play(event)


btn_play.on_clicked(on_play)
btn_reset.on_clicked(on_reset)
sld_speed.on_changed(on_speed)
for i, b in enumerate(attack_buttons):
    b.on_clicked(make_attack_handler(i))
fig.canvas.mpl_connect('key_press_event', on_key)

plt.show()
