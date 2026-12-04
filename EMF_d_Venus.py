import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.signal import fftconvolve


# ----------- CONSTANTS -----------
v = 2e7  # speed of current in the channel
eps_0 = 8.854187817e-12  # permittivity of free space
mu_0 = 4e-7 * np.pi  # permeability of free space
c = 1 / np.sqrt(mu_0 * eps_0)  # speed of light

# ----------- TIME -----------
T = 5e-3  # total time of observation
dt = 50e-6  # time interval
t = np.arange(0, T + dt, dt)



# ----------- CURRENT -----------
def ip(t):
  return 2.8e3 * 1.935 * ((np.exp((-5e4)*t) - np.exp((-2e5)*t)) + ((np.exp((-5e3)*t) - np.exp((-2e4)*t))/3))

current = ip(t)
print(f"Peak current = {np.max(current)/1000} kA")



# ----------- TORTUOUS CHANNEL -----------
def tortuous_channel(csv):
  df = pd.read_csv(csv)

  # columns
  channel = df[['xp', 'yp', 'zp']].to_numpy(dtype = float)

  return channel

# Read the channel
channel = tortuous_channel("C:\\Users\\modib\\OneDrive\\Desktop\\PRL\\CSVs\\Venus_Channel_Random_New.csv")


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

distance_km = np.array([2, 8, 15, 20, 35, 50])

P = {
    f"P{i+1}": np.array([0, d * 1000, 49000], dtype=float)
    for i, d in enumerate(distance_km)
}

point_names = list(P.keys())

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

    dI_dt = np.gradient(current, dt)

    out = np.zeros_like(step_field)

    for comp in range(3):
        out[:, comp] = fftconvolve(
            dI_dt,
            step_field[:, comp],
            mode='full'
        )[:len(current)] * dt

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



# ----------- DEFINE CHANNELS -----------

channels = {
    "Tortuous": channel
    # "Horizontal": horizontal_channel
}

results = {}

Q_tot = np.trapezoid(current, t)


# ----------- MAIN SIMULATION -----------

for ch_name, ch_points in channels.items():

    results[ch_name] = {}

    print(f"\nCalculating fields for {ch_name} channel...")

    for name, P_obs in P.items():

        print(f"Calculating {name} at {P_obs} ...")

        E_step, H_step, terms = full_channel_step_response(
            t, ch_points, P_obs, v, include_image=True
        )

        # Convolution with current waveform
        E = convolute_step_response(E_step, current, dt)

        H = convolute_step_response(H_step, current, dt)

        # Initial endpoint charge contribution
        E_init = initial_endpoint_charge_field(
            P_obs, ch_points, Q_tot, include_image=True
        )

        E += E_init[None, :]

        # Field magnitudes
        EF = np.linalg.norm(E, axis=1)
        MF = np.linalg.norm(H, axis=1)

        # Convert magnetic field intensity to magnetic flux density
        MF_nT = mu_0 * MF * 1e9

        results[ch_name][name] = {
            "P": P_obs,
            "E_step": E_step,
            "H_step": H_step,
            "E": E,
            "H": H,
            "EF": EF,
            "MF_nT": MF_nT,
            "terms": terms
        }

        print(
            f"{name}: Peak EF = {np.max(EF):.4e} V/m, "
            f"Peak MF = {np.max(MF_nT):.4e} nT"
        )

print("\nAll simulations completed.")


# ----------- PEAK FIELD EXTRACTION -----------

EF_tortuous = []

MF_tortuous = []

for name in point_names:

    EF_tortuous.append(
        np.max(results["Tortuous"][name]["EF"])
    )

    MF_tortuous.append(
        np.max(results["Tortuous"][name]["MF_nT"])
    )



# ----------- PLOTTING FUNCTION -----------

def plot_field_vs_distance(distance, field, title, ylabel):

    distance = np.asarray(distance)
    field = np.asarray(field)

    # Exclude zero or negative values for logarithmic scale
    valid = field > 0

    plt.figure(figsize=(9, 6))

    plt.plot(
        distance[valid],
        field[valid],
        marker='o',
        linewidth=2,
        markersize=7
    )

    plt.yscale('log')

    plt.xlabel("Distance (km)", fontsize=12)
    plt.ylabel(ylabel, fontsize=12)

    plt.title(title, fontsize=14)

    plt.xticks(distance)
    plt.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.show()


# ----------- TORTUOUS CHANNEL -----------

plot_field_vs_distance(
    distance_km,
    EF_tortuous,
    "Peak Electric Field vs Distance",
    "Peak Electric Field Magnitude (V/m)"
)

plot_field_vs_distance(
    distance_km,
    MF_tortuous,
    "Peak Magnetic Flux Density vs Distance",
    "Peak Magnetic Flux Density (nT)"
)