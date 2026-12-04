import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------- CONSTANTS -----------
v = 2e7  # speed of current in the channel
eps_0 = 8.854187817e-12  # permittivity of free space
mu_0 = 4e-7 * np.pi  # permeability of free space
c = 1 / np.sqrt(mu_0 * eps_0)  # speed of light

# ----------- TIME -----------
T = 750e-6  # total time of observation
dt = 50e-9  # time interval
t = np.arange(0, T + dt, dt)



# ----------- CURRENT -----------
def ip(t):
    return 2e4 * 1.935 * ((np.exp((-5e4) * t) - np.exp((-2e5) * t)) + ((np.exp((-5e3) * t) - np.exp((-2e4) * t)) / 3))


current = ip(t)
print(f"Peak current = {np.max(current) / 1000} kA")


# CURRENT_TYPE = "pulse"        # or "double_exp" for your ip()

CURRENT_TYPE = "double_exp"

def square_pulse(t, I0, t_on, width):
    return np.where((t >= t_on) & (t < t_on + width), I0, 0.0)

if CURRENT_TYPE == "pulse":
    current = square_pulse(t, 30e3, 5e-6, 50e-6)   # 30 kA, 50 µs (Lupò, Sec. IV)
else:
    current = ip(t)


# ----------- TORTUOUS CHANNEL -----------
def tortuous_channel(csv):
    df = pd.read_csv(csv)

    # columns
    channel = df[['xp', 'yp', 'zp']].to_numpy(dtype=float)

    return channel


# Read the channel
channel = tortuous_channel("C:\\Users\\modib\\OneDrive\\Desktop\\PRL\\CSVs\\channel_cloud_to_cloud.csv")

# ----------- CHANNEL STATISTICS -----------
segment_lengths = np.linalg.norm(np.diff(channel, axis=0), axis=1)

print("\n------------ Tortuous channel statistics ------------")
print("Number of points =", len(channel))
print("Number of segments =", len(segment_lengths))
print(f"Total channel length = {segment_lengths.sum():.3f} m")
print(f"Mean segment length = {segment_lengths.mean():.3f} m")
print(f"Minimum segment length = {segment_lengths.min():.3f} m")
print(f"Maximum segment length = {segment_lengths.max():.3f} m")
print("Start point =", channel[0])
print("End point =", channel[-1])
print("----------------------------------------------------")


# ----------- HORIZONTAL CHANNEL -----------
def horizontal_channel_paper():
    """
    Horizontal CC channel used in the paper:

    Start point Oc = [0, 0, 4000] m
    Length = 2 km
    Plane = yz-plane
    Number of segments = 20
    Segment length = 100 m

    Direction chosen along +y.
    """
    N = 20
    segment_length = 100.0

    O_c = np.array([0.0, 0.0, 4000.0])

    points = []

    for i in range(N + 1):
        point = O_c + np.array([0.0, i * segment_length, 0.0])
        points.append(point)

    return np.array(points)


horizontal_channel = horizontal_channel_paper()

horizontal_lengths = np.linalg.norm(np.diff(horizontal_channel, axis=0), axis=1)

print("\n------------ Horizontal channel statistics ------------")
print("Number of segments =", len(horizontal_lengths))
print("Total channel length =", np.sum(horizontal_lengths))
print("Mean segment length =", np.mean(horizontal_lengths))
print("Min segment length =", np.min(horizontal_lengths))
print("Max segment length =", np.max(horizontal_lengths))
print("Start point =", horizontal_channel[0])
print("End point =", horizontal_channel[-1])
print(f"------------------------------------------------------------")


# ----------- EULER-ANGLE LOCAL BASIS -----------
# Target:
# A -> (0, 0, 0)
# B -> (0, 0, h)

def local_basis_euler(A, B):
    """
    Translation + Euler-style rotation.

    Original segment:
        A = starting point
        B = ending point

    Target local coordinates:
        A_local = (0, 0, 0)
        B_local = (0, 0, h)
    """

    OS = B - A  # segment vector
    h = np.linalg.norm(OS)  # segment length

    if h == 0:
        raise ValueError("Zero-length segment found.")

    dx, dy, dz = OS  # extract the x, y, z components of the vector

    # Azimuth of the segment projection in xy-plane
    alpha = np.arctan2(dy, dx)  # theta

    # Inclination from +z-axis
    beta = np.arccos(dz / h)  # psi

    # First rotate about global z-axis by -alpha
    Rz = np.array([
        [np.cos(alpha), np.sin(alpha), 0.0],
        [-np.sin(alpha), np.cos(alpha), 0.0],
        [0.0, 0.0, 1.0]
    ])

    # Then rotate about y-axis by -beta
    Ry = np.array([
        [np.cos(beta), 0.0, -np.sin(beta)],
        [0.0, 1.0, 0.0],
        [np.sin(beta), 0.0, np.cos(beta)]
    ])

    # Global translated coordinates -> local coordinates
    R_global_to_local = Ry @ Rz

    # Local basis vectors expressed in global coordinates
    R_local_to_global = R_global_to_local.T

    x_cap = R_local_to_global[:, 0]
    y_cap = R_local_to_global[:, 1]
    z_cap = R_local_to_global[:, 2]

    return x_cap, y_cap, z_cap, h, R_global_to_local


# ----------- OBSERVATION POINTS -----------
P = {
        "P1": np.array([100, 0, 20], dtype=float),
        "P2": np.array([1000, 0, 20], dtype=float),
        "P3": np.array([100, 0, 3000], dtype=float),
        "P4": np.array([1000, 0, 3000], dtype=float),
        "P5": np.array([100e3, 0, 20], dtype=float),
        "P6": np.array([100e3, 0, 3000], dtype=float)

}
results = {}


# ----------- HEAVISIDE STEP FUNCTION -----------
def u(x):
    return np.where(x >= 0, 1.0, 0.0)


# ----------- OBSERVER POINT TO LOCAL CYLINDRICAL COORDINATES -----------
def obs_pt_to_local_cyl_euler(P, A, R_global_to_local):
    """
    Convert observer P from original global coordinates to
    local cylindrical coordinates of the segment.
    """

    R = P - A

    local = R_global_to_local @ R

    x = local[0]
    y = local[1]
    z = local[2]

    r = np.sqrt(x ** 2 + y ** 2)
    phi = np.arctan2(y, x)

    return r, phi, z


# ----------- STEP RESPONSE EMF OF ONE SEGMENT IN LOCAL CYLINDRICAL SYSTEM -----------
def seg_step_response(t_local, r, z, h, v):
    '''
    In local system, every segment behaves like a vertical radiator.

    Non-zero components :
    E_r, E_z, H_phi

    Zero components :
    E_phi, H_r, H_z
    '''

    # if R lies exactly above the tip of the channel then r = 0 - to avoid this we define
    r = max(r, 1e-6)

    # OR distance
    R1 = np.sqrt(r ** 2 + z ** 2)

    # SR distance
    R2 = np.sqrt(r ** 2 + (z - h) ** 2)

    # ----------- ELECTRIC FIELD -----------

    # ----------- z_0(t) -----------
    deno = (1 / (v ** 2)) - (1 / (c ** 2))

    term_1 = (t_local / v) - (z / c ** 2)
    frac = (t_local ** 2) - ((r / c) ** 2) - ((z / c) ** 2)
    term_2 = (term_1 ** 2) - (deno * frac)
    term_2 = np.maximum(term_2, 0.0)

    num = term_1 - np.sqrt(term_2)

    z_0 = num / deno


    # ----------- Some definitions -----------
    phi_1 = np.arctan2(-z, r)
    phi_2 = np.arctan2(z_0 - z, r)
    phi_h = np.arctan2(h - z, r)

    R0 = np.sqrt((r ** 2) + ((z - z_0) ** 2))

    factor = 1 / (v * 4 * np.pi * eps_0)
    denom = np.abs((-1 / v) - ((z_0 - z) / (c * R0)))
    denom = np.where(denom < 1e-30, 1e-30, denom)


    a = r / R1  # cos (alpha_1)
    b = z / R1  # sin (alpha_1)
    e = r / R2  # cos (alpha_2)
    d = (z - h) / R2  # sin (alpha_2)

    # Ig contribution to E_r
    Ig_half = factor * (((np.sin(phi_2) - np.sin(phi_1)) / r) + (r / (c * (R0 ** 2) * denom)))

    Ig_full = factor * ((np.sin(phi_h) - np.sin(phi_1)) / r)

    Ig = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, Ig_half, Ig_full))

    # Ip contribution to E_z
    Ip_half = factor * (((np.cos(phi_2) - np.cos(phi_1)) / r) + ((z - z_0) / (c * (R0 ** 2) * denom)))

    Ip_full = factor * ((np.cos(phi_h) - np.cos(phi_1)) / r)

    Ip = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, Ip_half, Ip_full))

    Eq1_r = ((-t_local) * u(t_local - (R1 / c)) * a) / (4 * np.pi * eps_0 * (R1 ** 2))
    Eq2_r = ((t_local - (h / v)) * u(t_local - (R2 / c) - (h / v)) * e) / (4 * np.pi * eps_0 * (R2 ** 2))

    Eq1_z = ((-t_local) * u(t_local - (R1 / c)) * b) / (4 * np.pi * eps_0 * (R1 ** 2))
    Eq2_z = ((t_local - (h / v)) * u(t_local - (R2 / c) - (h / v)) * d) / (4 * np.pi * eps_0 * (R2 ** 2))

    E_r = Ig + Eq1_r + Eq2_r
    E_z = Ip + Eq1_z + Eq2_z



    # ----------- MAGNETIC FIELD -----------
    # ----------- If(t) -----------
    If_half = (1 / (4 * np.pi)) * (((np.sin(phi_2) - np.sin(phi_1)) / r) + (r / (c * (R0 ** 2) * denom)))

    If_full = (1 / (4 * np.pi)) * ((np.sin(phi_h) - np.sin(phi_1)) / r)

    If = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, If_half, If_full))

    H_phi = If

    return {

        "Ig": Ig,
        "Eq1_r": Eq1_r,
        "Eq2_r": Eq2_r,

        "Ip": Ip,
        "Eq1_z": Eq1_z,
        "Eq2_z": Eq2_z,

        "If": If,

        "E_r": E_r,
        "E_z": E_z,

        "H_phi": H_phi
    }


# ----------- LOCAL CYLINDRICAL FIELDS -> GLOBAL CARTESIAN FIELDS -----------
def local_to_global_fields(E_r, E_z, H_phi, phi, x_cap, y_cap, z_cap):
    '''
    3D unit vectors -
    E_r_cap = [E_r_x, E_r_y, E_r_z]
    z_cap = [z_x, z_y, z_z]
    E_phi_cap = [E_phi_x, E_phi_y, E_phi_z]

    EMFs as vectors -
    E = [E_x, E_y, E_z] = (E_r * E_r_cap) + (E_phi * E_phi_cap) + (E_z * z_cap)
    H = [H_x, H_y, H_z] =  (H_r * E_r_cap) + (H_phi * E_phi_cap) + (H_z * z_cap)
    '''

    r_cap = (np.cos(phi) * x_cap) + (np.sin(phi) * y_cap)
    phi_cap = (-np.sin(phi) * x_cap) + (np.cos(phi) * y_cap)

    # Vectors

    # total EF in R' for one segment
    E = (E_r[:, None] * r_cap) + (E_z[:, None] * z_cap)

    # total MF in R' for one segment
    H = H_phi[:, None] * phi_cap

    # E_phi = H_r = H_z = 0

    return E, H


# ----------- STEP RESPONSE FOR THE WHOLE CHANNEL -----------
def full_channel_step_response(t, channel_points, P, v, include_image=True):
    '''
    Sum contribution from all channel segments.
    Also includes PEC image channel if include_image = True.
    '''

    # array of EF and MF (50000, 3)
    E_total = np.zeros((len(t), 3))
    H_total = np.zeros((len(t), 3))

    terms = {

        "Ig": np.zeros(len(t)),
        "Eq1_r": np.zeros(len(t)),
        "Eq2_r": np.zeros(len(t)),

        "Ip": np.zeros(len(t)),
        "Eq1_z": np.zeros(len(t)),
        "Eq2_z": np.zeros(len(t)),

        "If": np.zeros(len(t)),

        "E_r": np.zeros(len(t)),
        "E_z": np.zeros(len(t)),
        "H_phi": np.zeros(len(t))
    }

    # length of the channel (made piecewise)
    cum_len = 0.0

    for i in range(len(channel_points) - 1):
        A = channel_points[i]
        B = channel_points[i + 1]

        # segment length
        seg_len = np.linalg.norm(B - A)

        # delay time
        tau = cum_len / v
        # print(f"Time delay till seg {i} = {tau}")

        # update cum_length
        cum_len += seg_len
        # print(f"CUM_LEN till seg {i} = {cum_len}\n")

        # Image channel
        for image_flag in [False, True] if include_image else [False]:

            if image_flag:
                A_img = A.copy()
                B_img = B.copy()

                # PEC image below ground: z -> -z
                A_img[2] *= -1  # [2] means z coordinate in python
                B_img[2] *= -1

                A_use = B_img
                B_use = A_img

            else:
                A_use = A
                B_use = B

            x_cap, y_cap, z_cap, h, R_global_to_local = local_basis_euler(A_use, B_use)

            r, phi, z = obs_pt_to_local_cyl_euler(P, A_use, R_global_to_local)

            t_shift = t - tau
            valid_t = np.where(t_shift >= 0, t_shift, -1e9)

            resp = seg_step_response(valid_t, r, z, h, v)

            for key in terms:
                terms[key] += np.where(t_shift >= 0, resp[key], 0.0)

            E_r = np.where(t_shift >= 0, resp["E_r"], 0.0)
            E_z = np.where(t_shift >= 0, resp["E_z"], 0.0)
            H_phi = np.where(t_shift >= 0, resp["H_phi"], 0.0)

            E_seg, H_seg = local_to_global_fields(E_r, E_z, H_phi, phi, x_cap, y_cap, z_cap)

            E_total += E_seg
            H_total += H_seg


    return E_total, H_total, terms


# ----------- CONVOLUTION WITH ARBITRARY CURRENT -----------
def convolute_step_response(step_field, current, dt):
    '''
    Field due to arbitrary current:
    y(t) = ∫ dI/dτ * s(t - τ) dτ
    '''
    dI_dt = np.gradient(current, dt)

    out = np.zeros_like(step_field)

    for comp in range(3):  	# comp -> x=[0], y=[1], z=[2]
        out[:, comp] = np.convolve(dI_dt, step_field[:, comp], mode='full')[:len(current)] * dt

    return out


def initial_endpoint_charge_field(P, channel_points, Q_tot, include_image=True):
    P = np.asarray(P, dtype=float)
    pts = np.asarray(channel_points, dtype=float)
    mirror = np.array([1.0, 1.0, -1.0])
    sources = [(pts[0], +Q_tot), (pts[-1], -Q_tot)]
    if include_image:
        sources += [(pts[0] * mirror, -Q_tot), (pts[-1] * mirror, +Q_tot)]
    E_init = np.zeros(3)
    for pos, q in sources:
        R_vec = P - pos
        R = np.linalg.norm(R_vec)
        E_init += q * R_vec / (4 * np.pi * eps_0 * R**3)
    return E_init


# ----------- MAIN SIMULATION : TORTUOUS + HORIZONTAL -----------
channels = {
    "Tortuous": channel,
    "Horizontal": horizontal_channel
}

results = {}

Q_tot = np.trapezoid(current, t)     # charge moved by the current


for ch_name, ch_points in channels.items():

    results[ch_name] = {}

    for name, P_obs in P.items():
        E_step, H_step, terms = full_channel_step_response(
            t, ch_points, P_obs, v, include_image=True
        )

        E = convolute_step_response(E_step, current, dt)
        E_init = initial_endpoint_charge_field(P_obs, ch_points, Q_tot, include_image=True)
        E = E + E_init[None, :]  # static, NOT convolved
        H = convolute_step_response(H_step, current, dt)

        results[ch_name][name] = {
            "P": P_obs,
            "E_step": E_step,
            "H_step": H_step,
            "E": E,
            "H": H,
            "terms": terms
        }

# ----------- FIELD DIAGNOSTICS : TORTUOUS + HORIZONTAL -----------
for ch_name in ["Horizontal", "Tortuous"]:

    print(f"\n================ {ch_name} channel ================")

    for pname in P.keys():
        print(f"\n===== {pname} =====")

        E = results[ch_name][pname]["E"]
        H = results[ch_name][pname]["H"]

        print(f"Ex : min = {np.min(E[:, 0]):.3f}, max = {np.max(E[:, 0]):.3f}")
        print(f"Ey : min = {np.min(E[:, 1]):.3f}, max = {np.max(E[:, 1]):.3f}")
        print(f"Ez : min = {np.min(E[:, 2]):.3f}, max = {np.max(E[:, 2]):.3f}")

        print(f"Hx : min = {np.min(H[:, 0]):.6f}, max = {np.max(H[:, 0]):.6f}")
        print(f"Hy : min = {np.min(H[:, 1]):.6f}, max = {np.max(H[:, 1]):.6f}")
        print(f"Hz : min = {np.min(H[:, 2]):.6f}, max = {np.max(H[:, 2]):.6f}")



# ============================================================
#                          PLOTS
# ============================================================
time_us = t * 1e6
channel_names = ["Tortuous", "Horizontal"]
styles = {
    "Tortuous":   dict(color="blue", linestyle="-",  linewidth=1.6),
    "Horizontal": dict(color="red",  linestyle="--", linewidth=1.6),
}

XLIM_US = None      # e.g. (0, 600) to zoom on the first 600 µs
FIG_DPI = 150
SAVE_DIR = None     # e.g. "." to also save every figure as PNG


def _finish(fig, name):
    fig.tight_layout()
    if SAVE_DIR:
        fig.savefig(f"{SAVE_DIR}/{name}.png", dpi=FIG_DPI)
    plt.show()


# ---------------- 1. CURRENT WAVEFORM ----------------
fig = plt.figure(figsize=(9, 5), dpi=FIG_DPI)
plt.plot(time_us, current / 1000, linewidth=1.8)
plt.xlabel("Time (µs)")
plt.ylabel("Current (kA)")
plt.title("Lightning Current Waveform")
plt.grid(True, alpha=0.3)
if XLIM_US:
    plt.xlim(XLIM_US)
_finish(fig, "current_waveform")


# ------------- 2 & 3. FIELD PLOTS (2 x 2) -------------
def plot_field(point_name, field, stage):
    """
    field : "E" or "H"
    stage : "before" -> step response (before convolution, per 1 A step)
            "after"  -> after convolution with the current
                        (for E this includes the static initial end-charge field)
    """
    if field == "E":
        key = "E_step" if stage == "before" else "E"
        comps = ["Ex", "Ey", "Ez"]
        name = "Electric field"
        unit = "V/m per A" if stage == "before" else "V/m"
    else:
        key = "H_step" if stage == "before" else "H"
        comps = ["Hx", "Hy", "Hz"]
        name = "Magnetic field"
        unit = "A/m per A" if stage == "before" else "A/m"

    coords = P[point_name]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, dpi=FIG_DPI)
    axes = axes.flatten()

    for j, comp in enumerate(comps):
        for ch in channel_names:
            axes[j].plot(time_us, results[ch][point_name][key][:, j],
                         label=ch, **styles[ch])
        axes[j].set_title(comp)

    for ch in channel_names:
        axes[3].plot(time_us, np.linalg.norm(results[ch][point_name][key], axis=1),
                     label=ch, **styles[ch])
    axes[3].set_title(f"Total |{field}|")

    for ax in axes:
        ax.set_xlabel("Time (µs)")
        ax.set_ylabel(f"{name} ({unit})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        if XLIM_US:
            ax.set_xlim(XLIM_US)

    stage_txt = ("before convolution (step response)" if stage == "before"
                 else "after convolution")
    fig.suptitle(f"{name} at {point_name} "
                 f"(x, y, z) = ({coords[0]:g}, {coords[1]:g}, {coords[2]:g}) m"
                 f" - {stage_txt}", fontsize=13)
    _finish(fig, f"{field}_{stage}_{point_name}")


for point_name in P.keys():
    plot_field(point_name, "E", "before")
    plot_field(point_name, "E", "after")
    plot_field(point_name, "H", "before")
    plot_field(point_name, "H", "after")