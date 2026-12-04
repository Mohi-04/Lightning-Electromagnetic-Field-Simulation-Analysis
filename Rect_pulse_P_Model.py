import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ----------- CONSTANTS -----------
v = 2e7  # speed of current in the channel
eps_0 = 8.854187817e-12  # permittivity of free space
mu_0 = 4e-7 * np.pi  # permeability of free space
c = 1 / np.sqrt(mu_0 * eps_0)  # speed of light
TAU_Z0_DECAY = 10e-6  # Example: 10 microseconds; test sensitivity


# ----------- TIME -----------
T = 300e-3  # total time of observation
dt = 10e-6  # time interval
t = np.arange(0, T + dt, dt)

# ============================================================
# RECTANGULAR CURRENT PULSE FOR PETRARCA'S MODEL
# ============================================================

I0 = 20e3  # Pulse amplitude (A) = 20 kA
delta_t = 1e-3  # Pulse duration (s) = 1 microsecond

# Numerical time step dt is defined in the TIME section above.
# Ensure the pulse duration aligns with the time grid.
pulse_samples = int(round(delta_t / dt))

if not np.isclose(pulse_samples * dt, delta_t):
    raise ValueError(
        "delta_t must be an integer multiple of dt."
    )

delta_t = pulse_samples * dt

# Rectangular current:
# I(t) = I0 for 0 <= t < delta_t
# I(t) = 0 otherwise
current = np.zeros_like(t, dtype=float)
current[(t >= 0.0) & (t < delta_t)] = I0

# # ============================================================
# # RECTANGULAR CURRENT PULSE WITH PEAK FROM ip(t)
# # ============================================================
#
# def ip(t):
#     return 2e4 * 1.935 * (
#         (np.exp(-5e4 * t) - np.exp(-2e5 * t))
#         + (np.exp(-5e3 * t) - np.exp(-2e4 * t)) / 3
#     )
#
# I0 = np.max(ip(t))
# delta_t = 1e-6
#
# pulse_samples = int(round(delta_t / dt))
#
# current = np.zeros_like(t)
# current[:pulse_samples] = I0
#
# print(f"Peak current = {I0 / 1000:.3f} kA")
# print(f"Pulse duration = {pulse_samples * dt * 1e6:.3f} µs")

print("\n------------ Rectangular current pulse ------------")
print(f"Peak current       = {np.max(current) / 1e3:.3f} kA")
print(f"Pulse duration     = {delta_t * 1e6:.3f} microseconds")
print(f"Numerical time step= {dt * 1e9:.3f} ns")
print(f"Pulse samples      = {pulse_samples}")
print(f"Total observation  = {T * 1e6:.3f} microseconds")
print("---------------------------------------------------")

# Plot the input current
plt.figure(figsize=(9, 4))
plt.plot(t * 1e6, current / 1e3, linewidth=1.2)
plt.xlabel("Time (microseconds)")
plt.ylabel("Current (kA)")
plt.title("Rectangular Lightning Current Pulse")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()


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
    "P1": np.array([12.5e3, -11e3, 5e3], dtype=float),
    # "P1": np.array([-12.5e3, -11e3, 5e3], dtype=float),
    # "P2": np.array([-7e3, -12e3, 7e3], dtype=float),
    # "P3": np.array([5e3, -1e3, 5e3], dtype=float),
    # "P4": np.array([-1e3, -5e3, 0], dtype=float),
    # "P5": np.array([0, 250, 0], dtype=float),
    # "P6": np.array([0, 300, 0], dtype=float)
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
def seg_step_response(
        t_local, r, z, h, v,
        apply_z0_decay=False,
        tau_z0_decay=TAU_Z0_DECAY
):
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
    T_r_1 = (r * (-t_local * u(t_local - (R1 / c)))) / (4 * np.pi * eps_0 * (R1 ** 3))

    T_r_2 = (r * ((t_local - (h / v)) * u(t_local - (h / v) - (R2 / c)))) / (4 * np.pi * eps_0 * (R2 ** 3))

    T_z_1 = (z * (-t_local * u(t_local - (R1 / c)))) / (4 * np.pi * eps_0 * (R1 ** 3))

    T_z_2 = ((z - h) * ((t_local - (h / v)) * u(t_local - (h / v) - (R2 / c)))) / (4 * np.pi * eps_0 * (R2 ** 3))

    # ====================================================
    # z_0(t)
    # ====================================================

    deno = (1 / (v ** 2)) - (1 / (c ** 2))

    term_1 = (t_local / v) - (z / c ** 2)

    frac = (
            (t_local ** 2)
            - ((r / c) ** 2)
            - ((z / c) ** 2)
    )

    term_2 = (term_1 ** 2) - (deno * frac)

    term_2 = np.maximum(term_2, 0.0)

    num = term_1 - np.sqrt(term_2)

    z_0 = num / deno

    # ----------- Ig(t), Ip(t), If(t) -----------
    phi_1 = np.arctan2(-z, r)
    phi_2 = np.arctan2(z_0 - z, r)
    phi_h = np.arctan2(h - z, r)

    R0 = np.sqrt((r ** 2) + ((z - z_0) ** 2))

    factor = 1 / (v * 4 * np.pi * eps_0)
    denom = np.abs((-1 / v) - ((z_0 - z) / (c * R0)))
    denom = np.where(denom < 1e-30, 1e-30, denom)

    # Ig contribution to E_r
    Ig_half = factor * (((np.sin(phi_2) - np.sin(phi_1)) / r) + (r / (c * (R0 ** 2) * denom)))

    Ig_full = factor * ((np.sin(phi_h) - np.sin(phi_1)) / r)

    Ig = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, Ig_half, Ig_full))

    # Ip contribution to E_z
    Ip_half = factor * (((np.cos(phi_2) - np.cos(phi_1)) / r) + ((z - z_0) / (c * (R0 ** 2) * denom)))

    Ip_full = factor * ((np.cos(phi_h) - np.cos(phi_1)) / r)

    Ip = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, Ip_half, Ip_full))

    # ----------- Eq1_r, Eq2_r, Eq1_z, Eq2_z -----------
    a = r / R1  # cos (alpha_1)
    b = z / R1  # sin (alpha_1)
    e = r / R2  # cos (alpha_2)
    d = (z - h) / R2  # sin (alpha_2)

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

        "Tr1": T_r_1,
        "Tr2": T_r_2,
        "Ig": Ig,
        "Eq1_r": Eq1_r,
        "Eq2_r": Eq2_r,

        "Tz1": T_z_1,
        "Tz2": T_z_2,
        "Ip": Ip,
        "Eq1_z": Eq1_z,
        "Eq2_z": Eq2_z,

        "If": If,

        "E_r": E_r,
        "E_z": E_z,

        "H_phi": H_phi,

        "z0": z_0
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
        "Tr1": np.zeros(len(t)),
        "Tr2": np.zeros(len(t)),
        "Ig": np.zeros(len(t)),
        "Eq1_r": np.zeros(len(t)),
        "Eq2_r": np.zeros(len(t)),

        "Tz1": np.zeros(len(t)),
        "Tz2": np.zeros(len(t)),
        "Ip": np.zeros(len(t)),
        "Eq1_z": np.zeros(len(t)),
        "Eq2_z": np.zeros(len(t)),

        "If": np.zeros(len(t)),

        "E_r": np.zeros(len(t)),
        "E_z": np.zeros(len(t)),
        "H_phi": np.zeros(len(t)),

        "z0": np.zeros(len(t))
    }

    # Separate z0 records for each physical segment
    z0_records = []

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

            # Apply decay only to the final segment of the physical channel.
            is_last_segment = (i == len(channel_points) - 2)

            resp = seg_step_response(
                valid_t,
                r,
                z,
                h,
                v,
                apply_z0_decay=is_last_segment,
                tau_z0_decay=TAU_Z0_DECAY
            )

            # Store z0 for physical channel segments only (exclude image segments).
            if not image_flag:
                z0_local = np.where(t_shift >= 0, resp["z0"], np.nan)

                # Transform the local z0 coordinate into the global coordinate system.
                z0_global = A_use[2] + z0_local * z_cap[2]

                z0_records.append({
                    "segment": i + 1,
                    "z0_local": z0_local,
                    "z0_global": z0_global
                })

            for key in terms:
                terms[key] += np.where(t_shift >= 0, resp[key], 0.0)

            E_r = np.where(t_shift >= 0, resp["E_r"], 0.0)
            E_z = np.where(t_shift >= 0, resp["E_z"], 0.0)
            H_phi = np.where(t_shift >= 0, resp["H_phi"], 0.0)

            E_seg, H_seg = local_to_global_fields(E_r, E_z, H_phi, phi, x_cap, y_cap, z_cap)

            E_total += E_seg
            H_total += H_seg

            # print(f"\nImage reversal active?")
            # print(f"A_use -> {A_use}\n")
            # print(f"B_use -> {B_use}\n")

    terms["z0_segments"] = z0_records
    return E_total, H_total, terms


# ----------- CONVOLUTION WITH ARBITRARY CURRENT -----------

def rectangular_pulse_response(step_field, I0, pulse_samples):
    """
    Calculate the field response to a rectangular current pulse
    using the unit-step response.

    Parameters
    ----------
    step_field : ndarray, shape (N, 3)
        Unit-step response per ampere, with columns [x, y, z].
    I0 : float
        Pulse amplitude in amperes.
    pulse_samples : int
        Pulse duration expressed as a number of time samples.
    """
    step_field = np.asarray(step_field, dtype=float)

    if step_field.ndim != 2 or step_field.shape[1] != 3:
        raise ValueError("step_field must have shape (N, 3).")

    if not (1 <= pulse_samples < len(step_field)):
        raise ValueError("pulse_samples must be between 1 and N-1.")

    field = np.zeros_like(step_field)

    # Turn-on response
    field[:pulse_samples] = I0 * step_field[:pulse_samples]

    # Turn-off response: subtract the delayed step response
    field[pulse_samples:] = I0 * (
            step_field[pulse_samples:] - step_field[:-pulse_samples]
    )

    return field


# ----------- MAIN SIMULATION : TORTUOUS + HORIZONTAL -----------
channels = {
    "Tortuous": channel,
    "Horizontal": horizontal_channel
}

results = {}

for ch_name, ch_points in channels.items():

    results[ch_name] = {}

    for name, P_obs in P.items():
        E_step, H_step, terms = full_channel_step_response(
            t, ch_points, P_obs, v, include_image=True
        )

        E = rectangular_pulse_response(E_step, I0, pulse_samples)
        H = rectangular_pulse_response(H_step, I0, pulse_samples)

        # Check EF at 500 microseconds
        idx = np.argmin(np.abs(t - 500e-6))

        print(f"\n--- {ch_name}, {name} ---")
        print(f"Time (us): {t[idx] * 1e6:.3f}")
        print(f"Pulse EF magnitude (V/m): {np.linalg.norm(E[idx]):.6e}")
        print(f"Step EF magnitude (V/m/A): {np.linalg.norm(E_step[idx]):.6e}")
        print(
            "Delayed-step difference (V/m/A):",
            f"{np.linalg.norm(E_step[idx] - E_step[idx - pulse_samples]):.6e}"
        )

        results[ch_name][name] = {
            "P": P_obs,
            "E_step": E_step,
            "H_step": H_step,
            "E": E,
            "H": H,
            "terms": terms
        }

# ----------- LATE-TIME EF DIAGNOSTIC -----------

print("\n========== LATE-TIME EF DIAGNOSTIC ==========")

check_times_us = [10, 50, 100, 200, 300, 400, 490, 499, 500]

for ch_name in ["Horizontal", "Tortuous"]:
    for pname in P.keys():

        data = results[ch_name][pname]
        E = data["E"]
        E_step = data["E_step"]

        print(f"\n{ch_name} channel, {pname}")

        for time_us in check_times_us:
            idx = np.argmin(np.abs(t - time_us * 1e-6))

            E_mag = np.linalg.norm(E[idx])
            step_mag = np.linalg.norm(E_step[idx])

            print(
                f"t = {t[idx] * 1e6:7.2f} us | "
                f"|E_pulse| = {E_mag:.6e} V/m | "
                f"|E_step| = {step_mag:.6e} V/m/A"
            )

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
# SEPARATE EF AND MF PLOTS: 1 COLUMN × 4 ROWS
# Both channels, all observation points
# ============================================================

time_us = t * 1e6
time_ms = t * 1e3

for ch_name in channels:
    for pname in P:

        data = results[ch_name][pname]

        E = data["E"]
        H = data["H"]

        E_total = np.linalg.norm(E, axis=1)
        H_total = np.linalg.norm(H, axis=1)

        # ====================================================
        # 1. ELECTRIC FIELD: 4 ROWS × 1 COLUMN
        # ====================================================

        fig, axes = plt.subplots(
            4, 1,
            figsize=(11, 12),
            sharex=True
        )

        fig.suptitle(
            f"{ch_name} Channel — {pname}: Electric Field",
            fontsize=15
        )

        E_data = [
            ("Ex", E[:, 0]),
            ("Ey", E[:, 1]),
            ("Ez", E[:, 2]),
            ("Total |E|", E_total)
        ]

        for ax, (label, values) in zip(axes, E_data):
            # ax.plot(time_us, values, linewidth=1.0)
            ax.plot(time_ms, values, linewidth=1.0)
            ax.set_ylabel("EF (V/m)")
            ax.set_title(label)
            ax.grid(True, alpha=0.3)

        # axes[-1].set_xlabel("Time (µs)")
        axes[-1].set_xlabel("Time (ms)")

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.show()

        # ====================================================
        # 2. MAGNETIC FIELD: 4 ROWS × 1 COLUMN
        # ====================================================

        fig, axes = plt.subplots(
            4, 1,
            figsize=(11, 12),
            sharex=True
        )

        fig.suptitle(
            f"{ch_name} Channel — {pname}: Magnetic Field",
            fontsize=15
        )

        H_data = [
            ("Hx", H[:, 0]),
            ("Hy", H[:, 1]),
            ("Hz", H[:, 2]),
            ("Total |H|", H_total)
        ]

        for ax, (label, values) in zip(axes, H_data):
            # ax.plot(time_us, values, linewidth=1.0)
            ax.plot(time_ms, values, linewidth=1.0)
            ax.set_ylabel("MF (A/m)")
            ax.set_title(label)
            ax.grid(True, alpha=0.3)

        # axes[-1].set_xlabel("Time (µs)")
        axes[-1].set_xlabel("Time (ms)")

        plt.tight_layout(rect=[0, 0, 1, 0.97])
        plt.show()