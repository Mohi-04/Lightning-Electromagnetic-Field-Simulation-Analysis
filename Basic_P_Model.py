import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

# ----------- CONSTANTS -----------
v = 2e7  # speed of current in the channel
eps_0 = 8.854187817e-12  # permittivity of free space
mu_0 = 4e-7 * np.pi  # permeability of free space
c = 1 / np.sqrt(mu_0 * eps_0)  # speed of light

# ----------- TIME -----------
T = 100e-6  # total time of observation
dt = 2e-9  # time interval
t = np.arange(0, T + dt, dt)


# ----------- CURRENT -----------
def ip(t):
    return 2e4 * 1.935 * ((np.exp((-5e4) * t) - np.exp((-2e5) * t)) + ((np.exp((-5e3) * t) - np.exp((-2e4) * t)) / 3))


current = ip(t)
print(f"Peak current = {np.max(current) / 1000} kA")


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
      "P1": np.array([0, 1000, 0], dtype=float),
      "P2": np.array([0, 1000, 3000], dtype=float)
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
    T_r_1 = (r * (-t_local * u(t_local - (R1 / c)))) / (4 * np.pi * eps_0 * (R1 ** 3))

    T_r_2 = (r * ((t_local - (h / v)) * u(t_local - (h / v) - (R2 / c)))) / (4 * np.pi * eps_0 * (R2 ** 3))

    T_z_1 = (z * (-t_local * u(t_local - (R1 / c)))) / (4 * np.pi * eps_0 * (R1 ** 3))

    T_z_2 = ((z - h) * ((t_local - (h / v)) * u(t_local - (h / v) - (R2 / c)))) / (4 * np.pi * eps_0 * (R2 ** 3))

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


    # E_r = E_r_1 + Ig + Eq1_r + Eq2_r
    # E_z = E_z_1 + Ip + Eq1_z + Eq2_z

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

            # print(f"\nImage reversal active?")
            # print(f"A_use -> {A_use}\n")
            # print(f"B_use -> {B_use}\n")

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

        E = convolute_step_response(E_step, current, dt)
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

    for pname in ["P1", "P2"]:
        print(f"\n===== {pname} =====")

        E = results[ch_name][pname]["E"]
        H = results[ch_name][pname]["H"]

        print(f"Ex : min = {np.min(E[:, 0]):.3f}, max = {np.max(E[:, 0]):.3f}")
        print(f"Ey : min = {np.min(E[:, 1]):.3f}, max = {np.max(E[:, 1]):.3f}")
        print(f"Ez : min = {np.min(E[:, 2]):.3f}, max = {np.max(E[:, 2]):.3f}")

        print(f"Hx : min = {np.min(H[:, 0]):.6f}, max = {np.max(H[:, 0]):.6f}")
        print(f"Hy : min = {np.min(H[:, 1]):.6f}, max = {np.max(H[:, 1]):.6f}")
        print(f"Hz : min = {np.min(H[:, 2]):.6f}, max = {np.max(H[:, 2]):.6f}")




# --------------------------------------------
#                    PLOTS
# --------------------------------------------


# ----------- CUURENT WAVEFORM PLOT -----------
plt.figure(figsize=(9, 5), dpi=1500)
plt.plot(t * 1e6, current / 1000)
plt.xlabel("Time (µs)", fontsize = 13)
plt.ylabel("Current (kA)", fontsize = 13)
plt.title("Lightning Current Waveform", fontsize = 13)
plt.tick_params(axis='both', labelsize=13)
plt.grid(True)
plt.show()



# ==========================================================
#              GEOMETRY PLOTS (Paper Style)
# ==========================================================

print("Tortuous start :", channel[0])
print("Horizontal start :", horizontal_channel[0])
print("Tortuous end :", channel[-1])
print("Horizontal end :", horizontal_channel[-1])


# ----------------------------------------------------------
# Smooth channels ONLY for plotting
# ----------------------------------------------------------
from scipy.interpolate import splprep, splev


def smooth_channel(channel, n=2000):
    """
    Smooth 3D channel using parametric cubic spline.
    Only for visualization (does NOT affect physics).
    """

    channel = np.asarray(channel)

    tck, u = splprep(
        [channel[:, 0], channel[:, 1], channel[:, 2]],
        s=0,
        k=3
    )

    u_new = np.linspace(0, 1, n)

    x_new, y_new, z_new = splev(u_new, tck)

    return np.column_stack((x_new, y_new, z_new))


channel_plot = smooth_channel(channel, n=3000)
horizontal_plot = smooth_channel(horizontal_channel, n=800)

# ==========================================================
#                    3D GEOMETRY
# ==========================================================

fig = plt.figure(figsize=(9, 7), dpi=1500)
ax = fig.add_subplot(111, projection="3d")

# ==========================================================
# Remove Matplotlib 3D box
# ==========================================================

ax.grid(False)

for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
    axis.pane.fill = False
    axis.pane.set_edgecolor('white')
    axis._axinfo["grid"]['linewidth'] = 0

try:
    ax.w_xaxis.line.set_color((1, 1, 1, 0))
    ax.w_yaxis.line.set_color((1, 1, 1, 0))
    ax.w_zaxis.line.set_color((1, 1, 1, 0))
except AttributeError:
    pass

ax.set_axis_off()

# ==========================================================
# Custom coordinate axes
# ==========================================================

Lx1 = -600
Lx2 = 600

Ly = 2600
Lz = 5000

# x''
ax.plot([Lx1, Lx2], [0, 0], [0, 0],
        color='black', lw=1.6)

# y''
ax.plot([0, 0], [0, Ly], [0, 0],
        color='black', lw=1.6)

# z''
ax.plot([0, 0], [0, 0], [0, Lz],
        color='black', lw=1.6)

# ----------------------------------------------------------
# Tick marks
# ----------------------------------------------------------

for z in [1000, 2000, 3000, 4000, 5000]:
    ax.plot([-25, 25], [0, 0], [z, z],
            color='black', lw=0.8)

    ax.text(-120, -350, z,
            f"{z}",
            fontsize=13)

for y in [500, 1000, 1500, 2000, 2500]:
    ax.plot([0, 0], [y, y], [-25, 25],
            color='black', lw=0.8)

    ax.text(0, y, -220,
            f"{y}",
            fontsize=13)

for x in [-500, 500]:
    ax.plot([x, x], [0, 0], [-25, 25],
            color='black', lw=0.8)

    ax.text(x, -300, -170,
            f"{x}",
            fontsize=13)

# ----------------------------------------------------------
# Axis labels
# ----------------------------------------------------------

ax.text(Lx2 + 60, 0, 0, "x''",
        fontsize=13, fontweight='bold')

ax.text(0, Ly + 120, 0, "y''",
        fontsize=13, fontweight='bold')

ax.text(0, 0, Lz + 120, "z''",
        fontsize=13, fontweight='bold')

ax.text(0, 0, -180, "O''", fontsize=11)

# ==========================================================
# Plot channels
# ==========================================================

ax.plot(channel_plot[:, 0],
        channel_plot[:, 1],
        channel_plot[:, 2],
        color='blue',
        linestyle="-",
        lw=2.5,
        label="Tortuous")

ax.plot(horizontal_plot[:, 0],
        horizontal_plot[:, 1],
        horizontal_plot[:, 2],
        color='red',
        linestyle="--",
        lw=2.5,
        label="Horizontal")

# ==========================================================
# Observation points
# ==========================================================

P1 = P["P1"]
P2 = P["P2"]

ax.scatter(0, 0, 4000,
           color='black',
           s=80)

ax.text(0, 0, 4140,
        "Oc",
        fontsize=12,
        fontweight='bold')

ax.scatter(P1[0], P1[1], P1[2],
           color='black',
           s=60)

ax.text(P1[0],
        P1[1],
        P1[2] + 120,
        "P1",
        fontsize=12,
        fontweight='bold')

ax.scatter(P2[0], P2[1], P2[2],
           color='black',
           s=60)

ax.text(P2[0],
        P2[1],
        P2[2] + 120,
        "P2",
        fontsize=12,
        fontweight='bold')

# ==========================================================
# View
# ==========================================================

ax.set_xlim(-600, 600)
ax.set_ylim(-500, 2600)
ax.set_zlim(0, 5200)

ax.set_proj_type('ortho')

ax.view_init(elev=30,
             azim=-15)

ax.set_box_aspect((1.2, 2.7, 3.2))

# ax.set_title("Observation points P1 and P2. Tortuous and horizontal CC channels")

# ax.legend(loc="upper right")
ax.tick_params(axis='both', labelsize=15)
ax.legend(loc='center right', fontsize=15, markerscale=1.5)

plt.tight_layout()
plt.show()

# ==========================================================
#                 2D PROJECTIONS
# ==========================================================

fig, ax = plt.subplots(1, 3, figsize=(18, 5), dpi=1200)

# ----------------------------------------------------------
# Top view
# ----------------------------------------------------------

ax[0].plot(channel_plot[:, 1],
           channel_plot[:, 0],
           color='blue',
           linestyle="-",
           lw=2.5,
           label='Tortuous')

ax[0].plot(horizontal_plot[:, 1],
           horizontal_plot[:, 0],
           color='red',
           linestyle="--",
           lw=2.5,
           label='Horizontal')

ax[0].scatter(P1[1], P1[0], s=60, color='black')
ax[0].scatter(P2[1], P2[0], s=60, color='black')

ax[0].text(P1[1] + 20, P1[0], "P1")
ax[0].text(P2[1] + 20, P2[0], "P2")

ax[0].set_xlabel("y (m)")
ax[0].set_ylabel("x (m)")
ax[0].set_title("Top view")
ax[0].grid(True)
ax[0].legend()

# ----------------------------------------------------------
# Side view
# ----------------------------------------------------------

ax[1].plot(channel_plot[:, 1],
           channel_plot[:, 2],
           color='blue',
           linestyle="-",
           lw=2.5)

ax[1].plot(horizontal_plot[:, 1],
           horizontal_plot[:, 2],
           color='red',
           linestyle="--",
           lw=2.5)

ax[1].scatter(P1[1], P1[2], s=60, color='black')
ax[1].scatter(P2[1], P2[2], s=60, color='black')

ax[1].text(P1[1] + 20, P1[2], "P1")
ax[1].text(P2[1] + 20, P2[2], "P2")

ax[1].set_xlabel("y (m)")
ax[1].set_ylabel("z (m)")
ax[1].set_title("Side view")
ax[1].grid(True)

# ----------------------------------------------------------
# Front view
# ----------------------------------------------------------

ax[2].plot(channel_plot[:, 0],
           channel_plot[:, 2],
           color='blue',
           linestyle="-",
           lw=2.5)

ax[2].plot(horizontal_plot[:, 0],
           horizontal_plot[:, 2],
           color='red',
           linestyle="--",
           lw=2.5)

ax[2].scatter(P1[0], P1[2], s=60, color='black')
ax[2].scatter(P2[0], P2[2], s=60, color='black')

ax[2].text(P1[0] + 20, P1[2], "P1")
ax[2].text(P2[0] + 20, P2[2], "P2")

ax[2].set_xlabel("x (m)")
ax[2].set_ylabel("z (m)")
ax[2].set_title("Front view")
ax[2].grid(True)

plt.tight_layout()
plt.show()


# ----------- Smooth plotting using cubic spline -----------
def smooth_curve(x, y, points_between=40):
    """
    Draw a smooth cubic spline through every pair of
    consecutive computed points.

    This DOES NOT modify the simulation results.
    It only changes the appearance of the plot.
    """

    x = np.asarray(x)
    y = np.asarray(y)

    spline = CubicSpline(x, y, bc_type='natural')

    N = (len(x) - 1) * points_between + 1

    xs = np.linspace(x[0], x[-1], N)
    ys = spline(xs)

    return xs, ys


t_us = t * 1e6

# ----------- P1: Ez -----------
plt.figure(figsize=(8, 5), dpi=1500)

xh, yh = smooth_curve(
    t_us,
    results["Horizontal"]["P1"]["E"][:, 2],
    points_between=40
)

xt, yt = smooth_curve(
    t_us,
    results["Tortuous"]["P1"]["E"][:, 2],
    points_between=40
)

plt.plot(
    xh, yh,
    color='red',
    linewidth=2.5,
    label="Horizontal",
    linestyle="--"
)

plt.plot(
    xt, yt,
    color='blue',
    linewidth=2.5,
    label="Tortuous",
    linestyle="-"
)

plt.xlabel("Time (µs)", fontsize=15)
plt.ylabel("Ez Electric Field (V/m)", fontsize=15)
plt.title("Ez at P1")
plt.tick_params(axis='both', labelsize=15)
plt.grid(True)
plt.legend(fontsize=15)
plt.tight_layout()
plt.show()

# ----------- P1: Hx -----------
plt.figure(figsize=(8, 5), dpi=1500)
fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharex=True, dpi=1200)

xh, yh = smooth_curve(
    t_us,
    results["Horizontal"]["P1"]["H"][:, 0],
    points_between=40
)

xt, yt = smooth_curve(
    t_us,
    results["Tortuous"]["P1"]["H"][:, 0],
    points_between=40
)

ax[0].plot(
    xh, yh,
    color='red',
    linewidth=2.5,
    label="Horizontal",
    linestyle="--"
)

ax[0].plot(
    xt, yt,
    color='blue',
    linewidth=2.5,
    label="Tortuous",
    linestyle="-"
)

ax[0].set_title("Hx at P1", fontsize=15)
ax[0].set_xlabel("Time (µs)", fontsize=15)
ax[0].set_ylabel("Hx (A/m)", fontsize=15)
ax[0].grid(True)
ax[0].legend(fontsize=15)

# ----------- P1: Hy -----------

xh, yh = smooth_curve(
    t_us,
    results["Horizontal"]["P1"]["H"][:, 1],
    points_between=40
)

xt, yt = smooth_curve(
    t_us,
    results["Tortuous"]["P1"]["H"][:, 1],
    points_between=40
)

ax[1].plot(
    xh, yh,
    color='red',
    linewidth=2.5,
    label="Horizontal",
    linestyle="--"
)

ax[1].plot(
    xt, yt,
    color='blue',
    linewidth=2.5,
    label="Tortuous",
    linestyle="-"
)

ax[1].set_title("Hy at P1", fontsize=15)
ax[1].set_xlabel("Time (µs)", fontsize=15)
ax[1].set_ylabel("Hy (A/m)", fontsize=15)
plt.tick_params(axis='both', labelsize=15)
ax[1].grid(True)
ax[1].legend(fontsize=15)

plt.tight_layout()
plt.show()

# ----------- P2: EMFs -----------

plt.figure(figsize=(8, 5), dpi=1500)
fig, ax = plt.subplots(3, 2, figsize=(13, 10), sharex=True)

E_labels = ["Ex", "Ey", "Ez"]
H_labels = ["Hx", "Hy", "Hz"]

# --------------------------------------------------
# Electric Field
# --------------------------------------------------

for i in range(3):
    xh, yh = smooth_curve(
        t_us,
        results["Horizontal"]["P2"]["E"][:, i],
        points_between=40
    )

    xt, yt = smooth_curve(
        t_us,
        results["Tortuous"]["P2"]["E"][:, i],
        points_between=40
    )

    ax[i, 0].plot(
        xh, yh,
        color='red',
        linewidth=2.5,
        label="Horizontal",
        linestyle="--"
    )

    ax[i, 0].plot(
        xt, yt,
        color='blue',
        linewidth=2.5,
        label="Tortuous",
        linestyle="-"
    )

    ax[i, 0].set_ylabel(f"{E_labels[i]} (V/m)", fontsize=15)
    plt.tick_params(axis='both', labelsize=15)
    ax[i, 0].grid(True)

# --------------------------------------------------
# Magnetic Field
# --------------------------------------------------

for i in range(3):
    xh, yh = smooth_curve(
        t_us,
        results["Horizontal"]["P2"]["H"][:, i],
        points_between=40
    )

    xt, yt = smooth_curve(
        t_us,
        results["Tortuous"]["P2"]["H"][:, i],
        points_between=40
    )

    ax[i, 1].plot(
        xh, yh,
        color='red',
        linewidth=2.5,
        label="Horizontal",
        linestyle="--"
    )

    ax[i, 1].plot(
        xt, yt,
        color='blue',
        linewidth=2.5,
        label="Tortuous",
        linestyle="-"
    )

    ax[i, 1].set_ylabel(f"{H_labels[i]} (A/m)", fontsize=15)
    plt.tick_params(axis='both', labelsize=15)
    ax[i, 1].grid(True)

# --------------------------------------------------
# Titles
# --------------------------------------------------

ax[0, 0].set_title("Electric Field Components at P2", fontsize=15)
ax[0, 1].set_title("Magnetic Field Components at P2", fontsize=15)

# --------------------------------------------------
# Labels
# --------------------------------------------------

ax[2, 0].set_xlabel("Time (µs)", fontsize=15)
ax[2, 1].set_xlabel("Time (µs)", fontsize=15)

# --------------------------------------------------
# Legends
# --------------------------------------------------

plt.tick_params(axis='both', labelsize=15)
ax[0, 0].legend(fontsize=15)
ax[0, 1].legend()

plt.tight_layout()
plt.show()