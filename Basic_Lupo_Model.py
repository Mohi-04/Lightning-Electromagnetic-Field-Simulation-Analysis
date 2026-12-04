import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline


# ----------- CONSTANTS -----------

eps0 = 8.854187817e-12  # permittivity of free space
mu0 = 4e-7 * np.pi  # permeability of free space
eta0 = np.sqrt(mu0/eps0)    # Intrinsic impedance of free space (Ohm)
c = 1 / np.sqrt(mu0 * eps0)  # speed of light
v = 2e7  # speed of current in the channel

# ----------- TIME -----------
T = 20e-6                   # total time of observation
dt = 2e-9                   # time interval
t = np.arange(0, T + dt, dt)
Nt = len(t)





# ==========================================================
#                   CHANNEL INPUT
# ==========================================================

# ----------------------------------------------------------
# Tortuous Channel
# ----------------------------------------------------------

def tortuous_channel(csv_file):
    """
    Read the lightning channel coordinates from a CSV file.
    """

    df = pd.read_csv(csv_file)

    channel = df[["xp", "yp", "zp"]].to_numpy(dtype=float)

    return channel


# ----------------------------------------------------------
# Read Tortuous Channel
# ----------------------------------------------------------

tort_channel = tortuous_channel("C:\\Users\\modib\\OneDrive\\Desktop\\PRL\\CSVs\\channel_cloud_to_cloud.csv")

# ----------------------------------------------------------
# Tortuous Channel Statistics
# ----------------------------------------------------------

segment_lengths = np.linalg.norm(np.diff(tort_channel, axis=0), axis=1)

print("\nTORTUOUS CHANNEL")
print("------------------------------")
print("Number of points    :", len(tort_channel))
print("Number of segments  :", len(segment_lengths))
print("Total length        :", segment_lengths.sum(), "m")
print("Mean segment length :", segment_lengths.mean(), "m")
print("Minimum length      :", segment_lengths.min(), "m")
print("Maximum length      :", segment_lengths.max(), "m")
print("Start point         :", tort_channel[0])
print("End point           :", tort_channel[-1])


# ----------------------------------------------------------
# Horizontal Channel
# ----------------------------------------------------------

def horizontal_channel():
    """
    Horizontal channel used for validation.

    Start point        : (0, 0, 4000) m
    Channel length     : 2 km
    Direction          : +y
    Number of segments : 20
    Segment length     : 100 m
    """

    N = 20
    segment_length = 100.0

    O_c = np.array([0.0, 0.0, 4000.0])

    points = []

    for i in range(N + 1):

        point = O_c + np.array([0.0, i * segment_length, 0.0])

        points.append(point)

    return np.array(points)


# ----------------------------------------------------------
# Read Horizontal Channel
# ----------------------------------------------------------

horizontal_channel = horizontal_channel()

# ----------------------------------------------------------
# Horizontal Channel Statistics
# ----------------------------------------------------------

horizontal_lengths = np.linalg.norm(
    np.diff(horizontal_channel, axis=0),
    axis=1
)

print("\nHORIZONTAL CHANNEL")
print("------------------------------")
print("Number of points    :", len(horizontal_channel))
print("Number of segments  :", len(horizontal_lengths))
print("Total length        :", horizontal_lengths.sum(), "m")
print("Mean segment length :", horizontal_lengths.mean(), "m")
print("Minimum length      :", horizontal_lengths.min(), "m")
print("Maximum length      :", horizontal_lengths.max(), "m")
print("Start point         :", horizontal_channel[0])
print("End point           :", horizontal_channel[-1])



# ----------------------------------------------------------
# Vertical Channel
# ----------------------------------------------------------

def vertical_channel():
    """
    Vertical channel.

    Start point        : (0, 0, 3000) m
    Channel length     : 2 km
    Direction          : +z
    Number of segments : 20
    Segment length     : 100 m
    """

    N = 20
    segment_length = 100.0

    O_c = np.array([0.0, 0.0, 3000.0])

    points = []

    for i in range(N + 1):

        point = O_c + np.array([0.0, 0.0, i * segment_length])

        points.append(point)

    return np.array(points)


# ----------------------------------------------------------
# Read Vertical Channel
# ----------------------------------------------------------

vertical_channel = vertical_channel()

# ----------------------------------------------------------
# Vertical Channel Statistics
# ----------------------------------------------------------

vertical_lengths = np.linalg.norm(
    np.diff(vertical_channel, axis=0),
    axis=1
)

print("\nVERTICAL CHANNEL")
print("------------------------------")
print("Number of points    :", len(vertical_channel))
print("Number of segments  :", len(vertical_lengths))
print("Total length        :", vertical_lengths.sum(), "m")
print("Mean segment length :", vertical_lengths.mean(), "m")
print("Minimum length      :", vertical_lengths.min(), "m")
print("Maximum length      :", vertical_lengths.max(), "m")
print("Start point         :", vertical_channel[0])
print("End point           :", vertical_channel[-1])




# ----------------------------------------------------------
# Inclined Channel (45°)
# ----------------------------------------------------------

def inclined_channel():
    """
    Inclined channel.

    Start point        : (0, 0, 3000) m
    Channel length     : 2 km
    Inclination        : 45 degrees
    Plane              : yz-plane
    Number of segments : 20
    Segment length     : 100 m
    """

    N = 20
    segment_length = 100.0

    O_c = np.array([0.0, 0.0, 3000.0])

    dy = segment_length / np.sqrt(2)
    dz = segment_length / np.sqrt(2)

    points = [O_c]

    for i in range(N):

        point = points[-1] + np.array([0.0, dy, dz])

        points.append(point)

    return np.array(points)


# ----------------------------------------------------------
# Read Inclined Channel
# ----------------------------------------------------------

inclined_channel = inclined_channel()

# ----------------------------------------------------------
# Inclined Channel Statistics
# ----------------------------------------------------------

inclined_lengths = np.linalg.norm(
    np.diff(inclined_channel, axis=0),
    axis=1
)

print("\nINCLINED CHANNEL")
print("------------------------------")
print("Number of points    :", len(inclined_channel))
print("Number of segments  :", len(inclined_lengths))
print("Total length        :", inclined_lengths.sum(), "m")
print("Mean segment length :", inclined_lengths.mean(), "m")
print("Minimum length      :", inclined_lengths.min(), "m")
print("Maximum length      :", inclined_lengths.max(), "m")
print("Start point         :", inclined_channel[0])
print("End point           :", inclined_channel[-1])



# ==========================================================
#                   EULER LOCAL BASIS
# ==========================================================

def local_basis_euler(A, B):
    """
    Construct the local coordinate system of a channel segment
    using Euler rotations.

    Parameters
    ----------
    A : ndarray
        Starting point of the channel segment.

    B : ndarray
        Ending point of the channel segment.

    Returns
    -------
    x_cap : ndarray
        Local x-axis expressed in global coordinates.

    y_cap : ndarray
        Local y-axis expressed in global coordinates.

    z_cap : ndarray
        Local z-axis (channel direction) expressed in global coordinates.

    h : float
        Segment length.

    R_global_to_local : ndarray
        Rotation matrix from the global coordinate system
        to the local coordinate system.
    """

    # ------------------------------------------------------
    # Segment vector
    # ------------------------------------------------------

    segment = B - A

    # ------------------------------------------------------
    # Segment length
    # ------------------------------------------------------

    h = np.linalg.norm(segment)

    if h == 0:
        raise ValueError("Zero-length channel segment.")

    # ------------------------------------------------------
    # Cartesian components
    # ------------------------------------------------------

    dx, dy, dz = segment

    # ------------------------------------------------------
    # Euler angle : Azimuth
    # ------------------------------------------------------

    alpha = np.arctan2(dy, dx)

    # ------------------------------------------------------
    # Euler angle : Inclination
    # ------------------------------------------------------

    beta = np.arccos(dz / h)

    # ------------------------------------------------------
    # Rotation about global z-axis
    # ------------------------------------------------------

    Rz = np.array([
        [ np.cos(alpha),  np.sin(alpha), 0.0],
        [-np.sin(alpha),  np.cos(alpha), 0.0],
        [0.0,             0.0,           1.0]
    ])

    # ------------------------------------------------------
    # Rotation about local y-axis
    # ------------------------------------------------------

    Ry = np.array([
        [ np.cos(beta), 0.0, -np.sin(beta)],
        [0.0,           1.0,  0.0],
        [ np.sin(beta), 0.0,  np.cos(beta)]
    ])

    # ------------------------------------------------------
    # Global → Local transformation
    # ------------------------------------------------------

    R_global_to_local = Ry @ Rz

    # ------------------------------------------------------
    # Local → Global transformation
    # ------------------------------------------------------

    R_local_to_global = R_global_to_local.T

    # ------------------------------------------------------
    # Local basis vectors
    # ------------------------------------------------------

    x_cap = R_local_to_global[:, 0]

    y_cap = R_local_to_global[:, 1]

    z_cap = R_local_to_global[:, 2]

    return (
        x_cap,
        y_cap,
        z_cap,
        h,
        R_global_to_local
    )



# ==========================================================
#                  HEAVISIDE FUNCTION
# ==========================================================

def u(x):
    """
    Unit-step (Heaviside) function.

    u(x) = 0    for x < 0
         = 1    for x >= 0
    """

    return np.where(x >= 0.0, 1.0, 0.0)



# ==========================================================
#                   CURRENT PARAMETERS
# ==========================================================

# Pulse amplitude
I0 = 20e3      # A

# Pulse duration
delta_t = 1e-6 # s


# ==========================================================
#               RECTANGULAR CURRENT PULSE
# ==========================================================

def current_pulse(t_local, zp, h, I0 = 20e3, delta_t = 1e-6):
    """
    Rectangular current pulse used by Lupò.

    Parameters
    ----------
    t : ndarray
        Observation time.

    zp : float or ndarray
        Source position along the channel.

    I0 : float
        Pulse amplitude (A).

    delta_t : float
        Pulse duration (s).

    Returns
    -------
    I : ndarray
        Rectangular current pulse.
    """

    I = (
        I0
        * (
                u(t_local - zp / v)
                - u(t_local - zp / v - delta_t)
        )
        * (
                u(zp)
                - u(zp - h)
            )
        )

    return I

I = current_pulse(
    t,
    zp=0.0,      # pulse injected at the beginning of the segment
    h=1.0,       # any positive value so u(zp)-u(zp-h)=1
    I0=1,
    delta_t=1e-6
)


# ==========================================================
#                  OBSERVATION POINTS
# ==========================================================

P = {
    "P1": np.array([100.0,    0.0,   20.0]),
    "P2": np.array([1000.0,   0.0,   20.0]),
    "P3": np.array([100.0,    0.0, 3000.0]),
    "P4": np.array([1000.0,   0.0, 3000.0]),
    "P5": np.array([100000.0, 0.0,   20.0]),
    "P6": np.array([100000.0, 0.0, 3000.0])
}

# ----------------------------------------------------------
# Display information
# ----------------------------------------------------------

print("\nOBSERVATION POINTS")
print("------------------------------")

for name, point in P.items():
    print(f"{name} : {point}")





# ==========================================================
#      OBSERVER POINT TO LOCAL CYLINDRICAL COORDINATES
# ==========================================================

def obs_pt_to_local_cyl(P, A, R_global_to_local):
    """
    Transform the observer coordinates from the global
    Cartesian system to the local cylindrical system of
    the current channel segment.

    Parameters
    ----------
    P : ndarray
        Observer coordinates in the global system.

    A : ndarray
        Starting point of the current channel segment.

    R_global_to_local : ndarray
        Rotation matrix from the global coordinate system
        to the local coordinate system.

    Returns
    -------
    rho : float
        Radial distance from the channel axis.

    phi : float
        Azimuth angle in the local cylindrical system.

    z : float
        Axial coordinate in the local system.
    """

    # ------------------------------------------------------
    # Translate observer to the local origin
    # ------------------------------------------------------

    R = P - A

    # ------------------------------------------------------
    # Transform to local Cartesian coordinates
    # ------------------------------------------------------

    local = R_global_to_local @ R

    # ------------------------------------------------------
    # Local Cartesian coordinates
    # ------------------------------------------------------

    x = local[0]
    y = local[1]
    z = local[2]

    # ------------------------------------------------------
    # Local cylindrical coordinates
    # ------------------------------------------------------

    r = np.sqrt(x**2 + y**2)
    phi = np.arctan2(y, x)
    return r, phi, z




# ==============================================================
# STEP RESPONSE EMF OF ONE SEGMENT IN LOCAL CYLINDRICAL SYSTEM
# ==============================================================

def seg_step_response(t_local, r, z, h, v):
    """
    Compute the electromagnetic step response of a single
    channel segment in the local cylindrical coordinate system.

    Non-zero components:
        E_r
        E_z
        H_phi

    Zero components:
        E_phi
        H_r
        H_z
    """

    # ------------------------------------------------------
    # Avoid singularity at the channel axis
    # ------------------------------------------------------

    r = max(r, 1e-6)

    # ------------------------------------------------------
    # Distance from observer to the lower end of the segment
    # ------------------------------------------------------

    R1 = np.sqrt(r**2 + z**2)

    # ------------------------------------------------------
    # Distance from observer to the upper end of the segment
    # ------------------------------------------------------

    R2 = np.sqrt(r**2 + (z - h)**2)

    # ------------------------------------------------------
    #                   ELECTRIC FIELD
    # ------------------------------------------------------
    T_r_1 = (
                I0 * r *
             (
            (delta_t - t_local * u(t_local - (R1 / c)))
            +
            ((t - delta_t) * u(t - delta_t - (R1/c)))
             )
             ) / (4 * np.pi * eps0 * (R1 ** 3))

    T_r_2 = (
                I0 * r *
                (
                        (t_local - (h / v)) * u(t_local - (h / v) - (R2 / c))
                        +
                        (- delta_t - ((t_local - (h / v) - delta_t) * u(t_local - delta_t - (h / v) - (R2 / c))))
                )
             ) / (4 * np.pi * eps0 * (R2 ** 3))

    T_z_1 = (
                I0 * z *
                (
                        (delta_t - (t_local * u(t_local - (R1 / c))))
                        +
                        ((t - delta_t) * u(t_local - (R1 / c) - delta_t))
                )
            ) / (4 * np.pi * eps0 * (R1 ** 3))

    T_z_2 = (
                I0 * (z - h) *
                (
                        ((t_local - (h / v)) * u(t_local - (h / v) - (R2 / c)))
                        +
                        (- delta_t - ((t - (h/v) - delta_t) * u(t - (h/v) - (R2/c) - delta_t)))
                )
            ) / (4 * np.pi * eps0 * (R2 ** 3))



    # ------------------------------------------------------
    #                      z_0(t)
    # ------------------------------------------------------
    deno = (1 / (v ** 2)) - (1 / (c ** 2))

    term_1 = (t_local / v) - (z / c ** 2)
    frac = (t_local ** 2) - ((r / c) ** 2) - ((z / c) ** 2)
    term_2 = (term_1 ** 2) - (deno * frac)
    term_2 = np.maximum(term_2, 0.0)

    num = term_1 - np.sqrt(term_2)

    z_0 = num / deno



    # ------------------------------------------------------
    #                    Some definitions
    # ------------------------------------------------------
    phi_1 = np.arctan2(-z, r)
    phi_2 = np.arctan2(z_0 - z, r)
    phi_h = np.arctan2(h - z, r)

    R0 = np.sqrt((r ** 2) + ((z - z_0) ** 2))

    factor = I0 / (v * 4 * np.pi * eps0)
    denom = np.abs((-1 / v) - ((z_0 - z) / (c * R0)))
    denom = np.where(denom < 1e-30, 1e-30, denom)

    a = r / R1  # cos (alpha_1)
    b = z / R1  # sin (alpha_1)
    e = r / R2  # cos (alpha_2)
    d = (z - h) / R2  # sin (alpha_2)


    # ------------------------------------------------------
    # Ig contribution to E_r
    # ------------------------------------------------------

    Ig_half = factor * (((np.sin(phi_2) - np.sin(phi_1)) / r) + (r / (c * (R0 ** 2) * denom)))

    Ig_full = factor * ((np.sin(phi_h) - np.sin(phi_1)) / r)

    Ig = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, Ig_half, Ig_full))


    # ------------------------------------------------------
    # Ip contribution to E_z
    # ------------------------------------------------------
    Ip_half = factor * (((np.cos(phi_2) - np.cos(phi_1)) / r) + ((z - z_0) / (c * (R0 ** 2) * denom)))

    Ip_full = factor * ((np.cos(phi_h) - np.cos(phi_1)) / r)

    Ip = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, Ip_half, Ip_full))



    # ------------------------------------------------------
    #                  z_0(t - delta_t)
    # ------------------------------------------------------

    t_shift = t_local - delta_t

    deno = (1 / (v ** 2)) - (1 / (c ** 2))

    term_1 = (t_shift / v) - (z / c ** 2)
    frac = (t_shift ** 2) - ((r / c) ** 2) - ((z / c) ** 2)
    term_2 = (term_1 ** 2) - (deno * frac)
    term_2 = np.maximum(term_2, 0.0)

    num = term_1 - np.sqrt(term_2)

    z_0_shift = num / deno



    # ------------------------------------------------------
    #          Some definitions for (t - delta_t)
    # ------------------------------------------------------

    phi_2_shift = np.arctan2(z_0_shift - z, r)

    R0_shift = np.sqrt((r ** 2) + ((z - z_0_shift) ** 2))

    denom_shift = np.abs(
                            (-1 / v)
                            -
                            ((z_0_shift - z) / (c * R0_shift))
                        )

    denom_shift = np.where(denom_shift < 1e-30, 1e-30, denom_shift)


    # ------------------------------------------------------
    #     Ig contribution to E_r for (t - delta_t)
    # ------------------------------------------------------

    Ig_half_shift = factor * (
                                ((np.sin(phi_2_shift) - np.sin(phi_1)) / r)
                                +
                                (r / (c * (R0_shift ** 2) * denom_shift))
                             )

    Ig_full_shift = factor * (
                                (np.sin(phi_h) - np.sin(phi_1)) / r
                             )

    Ig_shift = np.where(z_0_shift < 0, 0.0, np.where(z_0_shift <= h, Ig_half_shift, Ig_full_shift))


    # ------------------------------------------------------
    #     Ip contribution to E_z for (t - delta_t)
    # ------------------------------------------------------

    Ip_half_shift = factor * (
        ((np.cos(phi_2_shift) - np.cos(phi_1)) / r)
        +
        ((z - z_0_shift) / (c * (R0_shift ** 2) * denom_shift))
    )

    Ip_full_shift = factor * (
        (np.cos(phi_h) - np.cos(phi_1)) / r
    )

    Ip_shift = np.where(
        z_0_shift < 0,
        0.0,
        np.where(
            z_0_shift <= h,
            Ip_half_shift,
            Ip_full_shift
        )
    )

    E_r = T_r_1 + T_r_2 + Ig + Ig_shift
    E_z = T_z_1 + T_z_2 + Ip + Ip_shift


    # ------------------------------------------------------
    #                   MAGNETIC FIELD, If(t)
    # ------------------------------------------------------
    If_half = ((I0 / (4 * np.pi)) *
               (
                       ((np.sin(phi_2) - np.sin(phi_1)) / r)
                       +
                       (r / (c * (R0 ** 2) * denom))
               ))

    If_full = ((I0 / (4 * np.pi)) *
               (
                       (np.sin(phi_h) - np.sin(phi_1)) / r)
               )

    If = np.where(z_0 < 0, 0.0, np.where(z_0 <= h, If_half, If_full))


    # ------------------------------------------------------
    #    If contribution to H_phi for (t - delta_t)
    # ------------------------------------------------------

    If_half_shift = ((I0 / (4 * np.pi)) *
                     (
                             ((np.sin(phi_2_shift) - np.sin(phi_1)) / r)
                             +
                             (r / (c * (R0_shift ** 2) * denom_shift))
                     )
                     )

    If_full_shift = ((I0 / (4 * np.pi)) *
                     (
                             (np.sin(phi_h) - np.sin(phi_1)) / r
                     )
                     )

    If_shift = np.where(z_0_shift < 0, 0.0, np.where(z_0_shift <= h, If_half_shift, If_full_shift))

    H_phi = If + If_shift


    return {

        "Tr1": T_r_1,
        "Tr2": T_r_2,
        "Ig": Ig,
        "Ig_shift": Ig_shift,

        "Tz1": T_z_1,
        "Tz2": T_z_2,
        "Ip": Ip,
        "Ip_shift": Ip_shift,

        "If": If,
        "If_shift": If_shift,

        "E_r": E_r,
        "E_z": E_z,

        "H_phi": H_phi
    }



# ==============================================================
#       LOCAL CYLINDRICAL FIELDS -> GLOBAL CARTESIAN FIELDS
# ==============================================================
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



# ==============================================================
#            STEP RESPONSE FOR THE WHOLE CHANNEL
# ==============================================================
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
        "Ig_shift": np.zeros(len(t)),

        "Tz1": np.zeros(len(t)),
        "Tz2": np.zeros(len(t)),
        "Ip": np.zeros(len(t)),
        "Ip_shift": np.zeros(len(t)),

        "If": np.zeros(len(t)),
        "If_shift": np.zeros(len(t)),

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

            r, phi, z = obs_pt_to_local_cyl(P, A_use, R_global_to_local)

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





# ==============================================================
#           MAIN SIMULATION : TORTUOUS + HORIZONTAL
# ==============================================================
channels = {
    "Horizontal": horizontal_channel,
    "Vertical": vertical_channel,
    "Inclined": inclined_channel,
    "Tortuous": tort_channel
}

results = {}

for ch_name, ch_points in channels.items():

    results[ch_name] = {}

    for name, P_obs in P.items():
        E_step, H_step, terms = full_channel_step_response(
            t, ch_points, P_obs, v, include_image=True
        )

        E = E_step
        H = H_step

        results[ch_name][name] = {
            "P": P_obs,
            "E_step": E_step,
            "H_step": H_step,
            "E": E,
            "H": H,
            "terms": terms
        }



# ==============================================================
#        FIELD DIAGNOSTICS : TORTUOUS + HORIZONTAL
# ==============================================================
for ch_name in [
    "Horizontal",
    "Vertical",
    "Inclined",
    "Tortuous"
]:

    print(f"\n================ {ch_name} channel ================")

    for pname in P:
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
plt.plot(t * 1e6, I / 1000)
plt.xlabel("Time (µs)")
plt.ylabel("Current (kA)")
plt.title("Lightning Current Waveform")
plt.tick_params(axis='both', labelsize=15)
plt.grid(True)
plt.show()


# --------------------------------------------
#      INDIVIDUAL TERM PLOTS
# --------------------------------------------

for obs in P.keys():

    terms = results["Horizontal"][obs]["terms"]

    # ======================================================
    # Radial terms
    # ======================================================

    fig, ax = plt.subplots(
        5, 1,
        figsize=(10,12),
        dpi=1500,
        sharex=True
    )

    names = ["Tr1", "Tr2", "Ig", "Ig_shift"]

    for i, name in enumerate(names):

        ax[i].plot(
            t*1e6,
            terms[name],
            lw=2
        )

        ax[i].set_ylabel(name, fontsize=15)
        ax[i].grid(True)
        ax[i].tick_params(axis='both', labelsize=15)

    total_Er = (
        terms["Tr1"] +
        terms["Tr2"] +
        terms["Ig"] +
        terms["Ig_shift"]
    )

    ax[4].plot(
        t*1e6,
        total_Er,
        'k',
        lw=2
    )

    ax[4].set_ylabel("Total", fontsize=15)
    ax[4].set_xlabel("Time (µs)", fontsize=15)
    ax[4].grid(True)
    ax[4].tick_params(axis='both', labelsize=15)

    fig.suptitle(
        rf"Individual Contributions to $E_r$ ({obs})",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()

    # ======================================================
    # Axial terms
    # ======================================================

    fig, ax = plt.subplots(
        5,1,
        figsize=(10,12),
        dpi=1500,
        sharex=True
    )

    names = ["Tz1", "Tz2", "Ip", "Ip_shift"]

    for i, name in enumerate(names):

        ax[i].plot(
            t*1e6,
            terms[name],
            lw=2
        )

        ax[i].set_ylabel(name, fontsize=15)
        ax[i].grid(True)
        ax[i].tick_params(axis='both', labelsize=15)

    total_Ez = (
        terms["Tz1"] +
        terms["Tz2"] +
        terms["Ip"] +
        terms["Ip_shift"]
    )

    ax[4].plot(
        t*1e6,
        total_Ez,
        'k',
        lw=2
    )

    ax[4].set_ylabel("Total", fontsize=15)
    ax[4].set_xlabel("Time (µs)", fontsize=15)
    ax[4].grid(True)
    ax[4].tick_params(axis='both', labelsize=15)

    fig.suptitle(
        rf"Individual Contributions to $E_z$ ({obs})",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()

    # ======================================================
    # Magnetic field
    # ======================================================

    fig, ax = plt.subplots(
    2, 1,
    figsize=(10, 6),
    dpi=1500,
    sharex=True
    )

    # --------------------------------------------------
    # Individual magnetic-field contributions
    # --------------------------------------------------

    ax[0].plot(
        t*1e6,
        terms["If"],
        lw=2,
        label=r"$I_f(t)$"
    )

    ax[0].plot(
        t*1e6,
        terms["If_shift"],
        lw=2,
        label=r"$I_f(t-\Delta t)$"
    )

    ax[0].plot(
        t*1e6,
        terms["H_phi"],
        lw=2,
        label=r"$H_\phi$"
    )

    ax[0].set_ylabel(r"$H_\phi$", fontsize=15)
    ax[0].grid(True)
    ax[0].legend(fontsize=12)
    ax[0].tick_params(axis='both', labelsize=15)

    # --------------------------------------------------
    # Total magnetic field
    # --------------------------------------------------

    total_H = (
        terms["If"] +
        terms["If_shift"]
    )

    ax[1].plot(
        t*1e6,
        total_H,
        'k',
        lw=2
    )

    ax[1].set_ylabel("Total", fontsize=15)
    ax[1].set_xlabel("Time (µs)", fontsize=15)
    ax[1].grid(True)
    ax[1].tick_params(axis='both', labelsize=15)

    fig.suptitle(
        rf"Contribution to $H_\phi$ ({obs})",
        fontsize=15
    )

    plt.tight_layout()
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

obs_points = list(P.values())
obs_labels = list(P.keys())

for label, point in zip(obs_labels, obs_points):

    ax.scatter(
        point[0],
        point[1],
        point[2],
        color="black",
        s=45
    )

    ax.text(
        point[0],
        point[1],
        point[2] + 120,
        label,
        fontsize=10
    )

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

for label, point in zip(obs_labels, obs_points):

    ax[0].scatter(
        point[1],
        point[0],
        s=45,
        color="black"
    )

    ax[0].text(
        point[1] + 20,
        point[0],
        label,
        fontsize=9
    )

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

for label, point in zip(obs_labels, obs_points):

    ax[1].scatter(
        point[1],
        point[2],
        s=45,
        color="black"
    )

    ax[1].text(
        point[1] + 20,
        point[2],
        label,
        fontsize=9
    )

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

for label, point in zip(obs_labels, obs_points):

    ax[2].scatter(
        point[0],
        point[2],
        s=45,
        color="black"
    )

    ax[2].text(
        point[0] + 20,
        point[2],
        label,
        fontsize=9
    )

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

# ==========================================================
#        ALL FIELD COMPONENTS AT EVERY OBSERVATION POINT
# ==========================================================

E_labels = [r"$E_x$", r"$E_y$", r"$E_z$"]
H_labels = [r"$H_x$", r"$H_y$", r"$H_z$"]

channel_styles = {
    "Horizontal": ("red", "--"),
    "Vertical": ("green", "-."),
    "Inclined": ("orange", ":"),
    "Tortuous": ("blue", "-")
}

for obs in P.keys():

    fig, ax = plt.subplots(
        3, 2,
        figsize=(12, 9),
        dpi=1200,
        sharex=True
    )

    # ------------------------------------------------------
    # Electric field
    # ------------------------------------------------------

    for i in range(3):

        for ch_name, (color, linestyle) in channel_styles.items():

            ax[i,0].plot(
                t_us,
                results[ch_name][obs]["E"][:, i],
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
                label=ch_name if i == 0 else None
            )

        ax[i,0].set_ylabel(
            f"{E_labels[i]} (V/m)",
            fontsize=12
        )

        ax[i,0].grid(True)
        ax[i,0].tick_params(labelsize=11)

        if i == 0:
            ax[i,0].legend(fontsize=10)

    # ------------------------------------------------------
    # Magnetic field
    # ------------------------------------------------------

    for i in range(3):

        for ch_name, (color, linestyle) in channel_styles.items():

            ax[i,1].plot(
                t_us,
                results[ch_name][obs]["H"][:, i],
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
                label=ch_name if i == 0 else None
            )

        ax[i,1].set_ylabel(
            f"{H_labels[i]} (A/m)",
            fontsize=12
        )

        ax[i,1].grid(True)
        ax[i,1].tick_params(labelsize=11)

        if i == 0:
            ax[i,1].legend(fontsize=10)

    # ------------------------------------------------------
    # Titles
    # ------------------------------------------------------

    ax[0,0].set_title(
        "Electric Field",
        fontsize=14
    )

    ax[0,1].set_title(
        "Magnetic Field",
        fontsize=14
    )

    # ------------------------------------------------------
    # X-axis labels
    # ------------------------------------------------------

    ax[2,0].set_xlabel(
        "Time (µs)",
        fontsize=12
    )

    ax[2,1].set_xlabel(
        "Time (µs)",
        fontsize=12
    )

    plt.suptitle(
        f"Comparison of Channel Geometries at {obs}",
        fontsize=15
    )

    plt.tight_layout()
    plt.show()