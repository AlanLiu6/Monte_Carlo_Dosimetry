import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from data_dictionary import (MaterialDB, MAC_Lookup, SP_Lookup
)
from grid import get_density_grid

# the code assumes photoelectric below 30 keV, Compton above, and no pair production.
# wrong for bone, metals and high E photons (>5MeV?), will change when I have time.

MEV_TO_J = 1.602176634e-13  # 1 MeV in Joules

def get_photon_MACs(material_id: int, energy_mev: float):
    #Returns linear attenuation mu (1/cm) and mass energy-absorption MEAC (cm^2/g).
    mat = MaterialDB[int(material_id)]
    if "MAC" not in mat:
        raise KeyError(f"Material ID {material_id} ({mat.get('name')}) has no 'MAC' table.")
    rho = float(mat["density"])
    mac_val, meac_val = MAC_Lookup(int(material_id), energy_mev)
    mu_linear = mac_val * rho  # (cm^2/g) * (g/cm^3) = 1/cm
    return mu_linear, meac_val # mu_linear is linear attenuation coeff


def get_electron_SPs(material_id: int, energy_mev: float):
    """Returns (S_col, S_rad) in MeV/cm."""
    mat = MaterialDB[int(material_id)]
    if "StoppingPower" not in mat:
        raise KeyError(f"Material ID {material_id} ({mat.get('name')}) has no 'StoppingPower' table.")
    rho = float(mat["density"])
    csp, rsp = SP_Lookup(int(material_id), energy_mev)
    return csp * rho, rsp * rho

def pos_to_voxel(x: float, y: float, dx: float, dy: float, n_rows: int, n_cols: int):
    col = int(np.floor(x / dx))
    row = int(np.floor(y / dy))
    if 0 <= row < n_rows and 0 <= col < n_cols:
        return row, col
    return None


M_E_C2 = 0.51099895  # electron rest energy, MeV


# =============================================================================
# ISSUE 1: boundary-aware free-path sampling
#   Original location: transport_photon, the block
#       u = ...; s = -np.log(u)/mu_linear; x += s*cos; y += s*sin
#       next_vox = pos_to_voxel(...)
#   which sampled s with the START voxel's mu, then evaluated the interaction in
#   whatever voxel the photon landed in.
#
#   Fix: sample the optical depth tau = -ln(u) once, then walk voxel by voxel
#   (Amanatides-Woo DDA), accumulating mu_i * path_length_i until tau is used up.
#   Photon energy is constant between interactions, so mu_i depends only on the
#   material of each voxel.
# =============================================================================
def _photon_mu(mat_id: int, energy_mev: float, cache: dict) -> float:
    mu = cache.get(mat_id)
    if mu is None:
        if "MAC" not in MaterialDB[mat_id]:
            mu = 0.0  # no data, treated as non-interacting
        else:
            mu, _ = get_photon_MACs(mat_id, energy_mev)
        cache[mat_id] = mu
    return mu


def march_to_interaction(x, y, theta, energy_mev, material_grid, dx, dy, rng):
    """
    Returns (x_int, y_int, row, col) of the interaction point, or None if the
    photon leaves the grid without interacting.
    """
    n_rows, n_cols = material_grid.shape
    tau_target = -np.log(max(float(rng.random()), 1e-12))

    ux, uy = np.cos(theta), np.sin(theta)
    col = int(np.floor(x / dx))
    row = int(np.floor(y / dy))
    if not (0 <= row < n_rows and 0 <= col < n_cols):
        return None

    inf = np.inf
    if ux > 0:
        step_col, t_max_x, t_delta_x = 1, ((col + 1) * dx - x) / ux, dx / ux
    elif ux < 0:
        step_col, t_max_x, t_delta_x = -1, (col * dx - x) / ux, -dx / ux
    else:
        step_col, t_max_x, t_delta_x = 0, inf, inf

    if uy > 0:
        step_row, t_max_y, t_delta_y = 1, ((row + 1) * dy - y) / uy, dy / uy
    elif uy < 0:
        step_row, t_max_y, t_delta_y = -1, (row * dy - y) / uy, -dy / uy
    else:
        step_row, t_max_y, t_delta_y = 0, inf, inf

    mu_cache = {}
    t_prev = 0.0
    tau_acc = 0.0

    while True:
        t_exit = min(t_max_x, t_max_y)
        mat_id = int(material_grid[row, col])
        mu = _photon_mu(mat_id, energy_mev, mu_cache)
        tau_seg = mu * (t_exit - t_prev)

        if mu > 0.0 and tau_acc + tau_seg >= tau_target:
            t_hit = t_prev + (tau_target - tau_acc) / mu
            return x + t_hit * ux, y + t_hit * uy, row, col

        tau_acc += tau_seg
        t_prev = t_exit

        if t_max_x < t_max_y:
            col += step_col
            t_max_x += t_delta_x
        else:
            row += step_row
            t_max_y += t_delta_y

        if not (0 <= row < n_rows and 0 <= col < n_cols):
            return None


# =============================================================================
# ISSUE 2: explicit interaction physics
#   Original location: transport_photon, the block
#       f_en = meac/mac; transferred_mev = energy_mev * f_en
#       e_theta = theta + uniform(-0.4, 0.4)
#       energy_mev -= transferred_mev
#       theta += uniform(-0.8, 0.8)
#   which removed the MEAN energy fraction every time and used arbitrary angles.
#
#   Fix: pick photoelectric / Compton / pair by their cross-section ratios, then
#   sample each with real kinematics. Compton uses exact Klein-Nishina
#   sampler, with the electron direction from momentum conservation.
#   MEAC is no longer needed: radiative losses are now handled by the electron
#   transport (issue 4), so the double-counting of mu_en is gone.
# =============================================================================
def get_process_probabilities(material_id: int, energy_mev: float):
    """
    Returns (p_photo, p_compton, p_pair), normalised to 1.

    BEST: define PartialMAC_Lookup(material_id, energy_mev) -> (photo, compton, pair)
    in cm^2/g (e.g. from NIST XCOM: photoelectric, incoherent, pair nuclear + electron)
    and it will be used automatically.

    FALLBACK (soft tissue only): photoelectric below 30 keV, Compton above, no pair.
    This is wrong for bone, metals, and for photons above ~5 MeV.
    """
    hook = globals().get("PartialMAC_Lookup")
    if hook is not None:
        photo, compton, pair = hook(int(material_id), energy_mev)
        tot = photo + compton + pair
        if tot <= 0.0:
            return 0.0, 1.0, 0.0
        return photo / tot, compton / tot, pair / tot
    if energy_mev < 0.03:
        return 1.0, 0.0, 0.0
    return 0.0, 1.0, 0.0


def sample_compton_eps(k: float, rng: np.random.Generator) -> float:
    """
    Exact Klein-Nishina sampling (composition + rejection, as in EGS/Geant4).
    k = E / (m_e c^2). Returns eps = E / E', so E' = E/eps and
    cos(theta) = 1 - (eps-1)/k.
    """
    e0 = 1.0 / (1.0 + 2.0 * k)          # minimum E'/E (backscatter)
    alpha1 = np.log(1.0 / e0)
    alpha2 = 0.5 * (1.0 - e0 * e0)
    p1 = alpha1 / (alpha1 + alpha2)
    while True:
        if rng.random() < p1:
            r = e0 ** float(rng.random())                 # E'/E = exp(-alpha1 * u)
        else:
            r = float(np.sqrt(e0 * e0 + (1.0 - e0 * e0) * rng.random()))
        onecost = (1.0 - r) / (r * k)
        sint2 = onecost * (2.0 - onecost)
        g = 1.0 - r * sint2 / (1.0 + r * r)
        if g >= rng.random():
            return 1.0 / r


def _deposit(energy_deposit_j, row, col, e_mev):
    energy_deposit_j[row, col] += e_mev * MEV_TO_J


def transport_photon(
    x: float,
    y: float,
    theta: float,
    energy_mev: float,
    material_grid: np.ndarray,
    energy_deposit_j: np.ndarray,
    dx: float,
    dy: float,
    rng: np.random.Generator,
    cutoff_mev: float = 0.01,
):
    """
    Follows one photon (and its Compton-scattered continuation) until it is
    absorbed, escapes, or drops below cutoff.

    Returns (secondary_electrons, secondary_photons), each a list of
    (x, y, theta, energy_mev). Secondary photons are annihilation photons.

    NOTE: scattering is a 2D approximation: the in-plane deflection equals the
    full Klein-Nishina polar angle with a random +/- sign, so energy-angle
    kinematics are exact but out-of-plane scatter is not modelled.
    """
    secondary_electrons = []
    secondary_photons = []
    last_vox = None
    escaped = False

    while energy_mev > cutoff_mev:
        hit = march_to_interaction(x, y, theta, energy_mev, material_grid, dx, dy, rng)
        if hit is None:
            escaped = True
            break
        x, y, row, col = hit
        last_vox = (row, col)
        mat_id = int(material_grid[row, col])

        p_photo, p_compton, _ = get_process_probabilities(mat_id, energy_mev)
        r = float(rng.random())

        if r < p_photo:
            # Photoelectric: photon absorbed, electron gets E (binding energy and
            # fluorescence neglected; fine for low-Z tissue). Emission angle is
            # isotropic in the plane here (Sauter distribution would be better).
            if energy_mev > cutoff_mev:
                secondary_electrons.append((x, y, float(rng.uniform(0.0, 2.0 * np.pi)), energy_mev))
            energy_mev = 0.0
            break

        elif r < p_photo + p_compton:
            k = energy_mev / M_E_C2
            eps = sample_compton_eps(k, rng)
            cos_t = min(1.0, max(-1.0, 1.0 - (eps - 1.0) / k))
            theta_s = float(np.arccos(cos_t))

            e_scat = energy_mev / eps
            t_e = energy_mev - e_scat

            sign = 1.0 if rng.random() < 0.5 else -1.0
            # momentum conservation: cot(phi_e) = (1 + k) tan(theta_s / 2),
            # electron leaves on the opposite side of the photon
            phi_e = float(np.arctan2(1.0, (1.0 + k) * np.tan(0.5 * theta_s)))

            if t_e > cutoff_mev:
                secondary_electrons.append((x, y, theta - sign * phi_e, t_e))
            else:
                _deposit(energy_deposit_j, row, col, t_e)

            energy_mev = e_scat
            theta = theta + sign * theta_s

        else:
            # Pair production. Kinetic energy hv - 2 m_e c^2 shared between e- and e+
            # (flat split, forward emission). The positron is transported with
            # electron stopping powers (small error), and its annihilation photons
            # are emitted at the production site (assumes positron range << mfp).
            t_tot = max(energy_mev - 2.0 * M_E_C2, 0.0)
            f = float(rng.random())
            for t_k in (f * t_tot, (1.0 - f) * t_tot):
                if t_k > cutoff_mev:
                    secondary_electrons.append((x, y, theta, t_k))
                else:
                    _deposit(energy_deposit_j, row, col, t_k)
            a = float(rng.uniform(0.0, 2.0 * np.pi))
            secondary_photons.append((x, y, a, M_E_C2))
            secondary_photons.append((x, y, a + np.pi, M_E_C2))
            energy_mev = 0.0
            break

    # Photon fell below cutoff inside the grid: deposit remainder locally
    if not escaped and 0.0 < energy_mev <= cutoff_mev and last_vox is not None:
        _deposit(energy_deposit_j, last_vox[0], last_vox[1], energy_mev)

    return secondary_electrons, secondary_photons


# =============================================================================
# ISSUE 4: collision vs radiative stopping power
#   Original location: get_electron_linear_sp, which returned (CSP+RSP)*rho, and
#   transport_electron, which deposited all of  s_linear*step_size  locally.
#
#   Fix: only the collision part is deposited locally. The radiative part is
#   accumulated and emitted as a bremsstrahlung photon (forward-directed) each
#   time it reaches the cutoff. Photons go back on the caller's photon stack.
#   Radiative energy below cutoff at the end is dropped (tiny).
# =============================================================================



def transport_electron(
    x: float,
    y: float,
    theta: float,
    energy_mev: float,
    material_grid: np.ndarray,
    energy_deposit_j: np.ndarray,
    dx: float,
    dy: float,
    rng: np.random.Generator,
    step_size_cm: float = 0.05,
    cutoff_mev: float = 0.01,
):
    """Returns a list of bremsstrahlung photons (x, y, theta, energy_mev)."""
    n_rows, n_cols = material_grid.shape
    brem_photons = []
    rad_accum = 0.0
    last_vox = None
    escaped = False

    while energy_mev > cutoff_mev:
        vox = pos_to_voxel(x, y, dx, dy, n_rows, n_cols)
        if vox is None:
            escaped = True
            break
        row, col = vox
        last_vox = vox
        mat_id = int(material_grid[row, col])

        if "StoppingPower" not in MaterialDB[mat_id]:
            x += step_size_cm * np.cos(theta)
            y += step_size_cm * np.sin(theta)
            continue

        s_col, s_rad = get_electron_SPs(mat_id, energy_mev)
        s_tot = s_col + s_rad
        d_tot = min(energy_mev, s_tot * step_size_cm)
        f_col = s_col / s_tot if s_tot > 0.0 else 1.0
        d_col = d_tot * f_col
        d_rad = d_tot - d_col

        _deposit(energy_deposit_j, row, col, d_col)

        rad_accum += d_rad
        if rad_accum >= cutoff_mev:
            brem_photons.append((x, y, theta, rad_accum))
            rad_accum = 0.0

        energy_mev -= d_tot

        x += step_size_cm * np.cos(theta)
        y += step_size_cm * np.sin(theta)
        # unchanged here; see issue 5 (should be Highland/Moliere, energy dependent)
        theta += float(rng.uniform(-0.15, 0.15))

    # Electron stopped below cutoff inside the grid: deposit the remainder locally
    if not escaped and energy_mev > 0.0 and last_vox is not None:
        _deposit(energy_deposit_j, last_vox[0], last_vox[1], energy_mev)

    return brem_photons


# =============================================================================
# simulate_beam: only the history loop changes (photon stack so annihilation and
# bremsstrahlung photons are transported too). Everything else is as before.
# =============================================================================
def simulate_beam(
    material_grid: np.ndarray,
    material_db: dict | None = None,
    dx: float = 0.1,
    dy: float = 0.1,
    slice_thickness_cm: float = 1.0,
    n_histories: int = 1000,
    beam_energy_mev: float = 6.0,
    seed: int = 4,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_rows, n_cols = material_grid.shape

    density_grid = get_density_grid(material_grid, material_db)
    energy_deposit_j = np.zeros((n_rows, n_cols), dtype=np.float64)

    start_x = 0.5 * n_cols * dx
    start_y = 0.01
    start_theta = np.pi / 2.0

    for _ in range(n_histories):
        x0 = start_x + float(rng.uniform(-0.2, 0.2))
        photon_stack = [(x0, start_y, start_theta, beam_energy_mev)]

        while photon_stack:
            px, py, pth, pe = photon_stack.pop()
            electrons, new_photons = transport_photon(
                px, py, pth, pe, material_grid, energy_deposit_j, dx, dy, rng
            )
            photon_stack.extend(new_photons)

            for ex, ey, eth, ee in electrons:
                brem = transport_electron(
                    ex, ey, eth, ee, material_grid, energy_deposit_j, dx, dy, rng
                )
                photon_stack.extend(brem)

    voxel_vol_cm3 = dx * dy * slice_thickness_cm
    mass_kg = density_grid * voxel_vol_cm3 * 1e-3

    dose_gy = np.zeros_like(energy_deposit_j)
    valid = mass_kg > 0
    dose_gy[valid] = energy_deposit_j[valid] / mass_kg[valid]
    return dose_gy
