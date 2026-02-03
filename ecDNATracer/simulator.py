import numpy as np
from scipy.stats import maxwell, uniform
from scipy.spatial import KDTree
import matplotlib.pyplot as plt

def get_sigma(gd=1,s1=0.085):
    sigmasq = 0.025**2
    k = (s1*s1-2*sigmasq)/1
    ssq = 2*sigmasq+k*gd
    return np.sqrt(ssq)

def get_random_sphere(rnuc=5):
    # Step 1: Sample a random direction uniformly.
    # Generate a random 3D vector with normally distributed components.
    direction = np.random.randn(3)
    # Normalize to unit length.
    direction /= np.linalg.norm(direction)

    # Step 2: Sample the radius with proper weighting.
    # Uniform sampling in volume means the radius R should be sampled via R = r * u^(1/3)
    u = np.random.rand()  # uniform in [0, 1)
    R = rnuc * u ** (1/3)

    # Multiply the unit direction by the sampled radius.
    xs = R * direction
    return xs

def get_1trace(size=252, rnuc=5, is_linear=False):
    """
    Simulate one polymer trace inside a spherical nucleus of radius `rnuc`.

    Parameters
    ----------
    size : int
        Number of segments (returns `size+1` coordinates including the start).
    rnuc : float
        Nuclear radius; all points must lie within this sphere.
    is_linear : bool, default False
        If False (default): make a *ring-like* polymer by approximately
        zeroing the net displacement (random closed loop).
        If True: make a *linear* polymer (no closure constraint).

    Returns
    -------
    X : (size+1, 3) ndarray
        3D coordinates of the polymer.
    """
    while True:
        # random start location inside the nucleus
        xs = get_random_sphere(rnuc=rnuc)

        # sample step lengths and directions
        r = maxwell.rvs(scale=get_sigma(gd=1, s1=0.085), size=size)
        phi = uniform.rvs(0, 2*np.pi, size=size)
        theta = uniform.rvs(0, np.pi, size=size)

        dxs = np.array([
            r * np.sin(theta) * np.cos(phi),
            r * np.sin(theta) * np.sin(phi),
            r * np.cos(theta)
        ]).T

        if not is_linear:
            # approximate ring closure: enforce ~zero net displacement
            dxs -= np.mean(dxs, axis=0)

        # build absolute coordinates from steps
        X = np.vstack((np.zeros((1, 3)), np.cumsum(dxs, axis=0))) + xs.T

        # reject if any point leaves the nucleus
        if np.all(np.linalg.norm(X, axis=-1) < rnuc):
            break

    return X


def simulate_traces(
    NC=30, NR=252, pmin=0.3, pmax=0.7, lam_noise=10, rnuc=5, plt_val=True,
    hm_F=10000, hm_T=20000, sigma_T=10000, sigma_F=20000, hmin=5000,
    is_linear=False,
    dic_hyb_color=None,
):
    """
    Simulate NC polymer traces (NR rounds) inside a spherical nucleus and emit an (N x 7) table.

    Returns
    -------
    X : (NC, NR+1, 3)
        The simulated true polymer coordinates for each chain (ring/linear), before dropout.
    ps : (NR,)
        Per-round true-spot keep probabilities (sampled U[pmin, pmax]).
    Xf : (N, 7)
        Concatenated observed spots (true + noise) with columns:
        (z, x, y, ground_truth, logH, col, iR)
          - ground_truth: 1 for true, 0 for noise
          - logH: np.log(brightness), brightness > 0 by construction
          - col: integer in {0,1,2} looked up from dic_hyb_color[iR+1] (1-indexed)
          - iR: round index in [0, NR-1]
    """
    if dic_hyb_color is None:
        # Fallback: cycle 0,1,2 by round if no dict is provided
        dic_hyb_color = {i+1: (i % 3) for i in range(NR)}
    else:
        # Basic sanity: ensure keys cover 1..NR (you can relax this if desired)
        # Missing keys will default to 0.
        pass

    # ---- simulate true chains
    X = []
    for _ in range(NC):
        xs = get_1trace(size=NR, rnuc=rnuc, is_linear=is_linear)
        X.append(xs)
    X = np.array(X)  # (NC, NR+1, 3)

    # Flatten true points to (NC*NR, 3) and attach round indices
    # We drop the initial index 0 or keep all? Your original kept all NR+1 points.
    # To stay consistent with your previous Xf building from X[:, i], we’ll keep ALL points
    # and define iR for coordinates 0..NR-1 by repeating the last round index for the final point.
    # If you prefer strict 0..NR-1 mapping, the typical choice is to drop the initial zero point
    # or map segments; here we map points 0..NR (NR+1 points) to iR 0..NR-1 by clipping.
    nc, npts, _ = X.shape  # npts = NR+1
    true_xyz = X.reshape(-1, 3)                                   # (NC*(NR+1), 3)
    # Round index per point: clip to [0, NR-1]
    iR_true = np.tile(np.arange(npts), nc)
    iR_true = np.clip(iR_true, 0, NR-1)

    # Per-round keep probabilities for true points
    ps = np.random.uniform(pmin, pmax, NR)                        # (NR,)
    p_keep = ps[iR_true]                                          # (NC*(NR+1),)
    keep_true = np.random.rand(true_xyz.shape[0]) < p_keep
    true_xyz = true_xyz[keep_true]
    iR_true  = iR_true[keep_true]

    # ---- simulate noise points per round
    noise_xyz = []
    noise_iR = []
    for ir in range(NR):
        n_irr = np.random.poisson(lam=lam_noise)
        if n_irr > 0:
            pts = [get_random_sphere(rnuc=rnuc) for _ in range(n_irr)]
            noise_xyz.append(np.asarray(pts))
            noise_iR.append(np.full(n_irr, ir, dtype=int))
    if len(noise_xyz):
        noise_xyz = np.vstack(noise_xyz)
        noise_iR  = np.concatenate(noise_iR)
    else:
        noise_xyz = np.zeros((0, 3))
        noise_iR  = np.zeros((0,), dtype=int)

    # ---- brightness and labels
    # True brightness
    n_true = true_xyz.shape[0]
    H_true = hmin + np.abs(np.random.normal(hm_T, sigma_T, size=n_true))
    # Noise brightness
    n_noise = noise_xyz.shape[0]
    H_noise = hmin + np.abs(np.random.normal(hm_F, sigma_F, size=n_noise))

    # Ground-truth flags
    gt_true  = np.ones(n_true, dtype=int)
    gt_noise = np.zeros(n_noise, dtype=int)

    # ---- colors from dic_hyb_color (1-indexed keys)
    # Build a vectorized lookup for rounds 0..NR-1
    col_map = np.zeros(NR, dtype=int)
    for k in range(1, NR+1):
        col_map[k-1] = dic_hyb_color.get(k, 0)  # default to 0 if missing

    col_true  = col_map[iR_true]
    col_noise = col_map[noise_iR]

    # ---- assemble output rows (z, x, y, ground_truth, logH, col, iR)
    # Reorder coords from (x,y,z) -> (z,x,y)
    if n_true:
        zxy_true = np.stack([true_xyz[:, 2], true_xyz[:, 0], true_xyz[:, 1]], axis=1)
        Xf_true = np.column_stack([
            zxy_true,
            gt_true,
            np.log(H_true),
            col_true,
            iR_true,
        ])
    else:
        Xf_true = np.zeros((0, 7))

    if n_noise:
        zxy_noise = np.stack([noise_xyz[:, 2], noise_xyz[:, 0], noise_xyz[:, 1]], axis=1)
        Xf_noise = np.column_stack([
            zxy_noise,
            gt_noise,
            np.log(H_noise),
            col_noise,
            noise_iR,
        ])
    else:
        Xf_noise = np.zeros((0, 7))

    Xf = np.vstack([Xf_true, Xf_noise])

    # ---- optional plots (update to use new columns)
    if plt_val:
        # Plot true chains in XY (from X) for context
        for xs in X:
            plt.plot(xs[:, 0], xs[:, 1], lw=0.7)
        th = np.linspace(0, 2*np.pi, 200)
        plt.plot(rnuc*np.cos(th), rnuc*np.sin(th), ls='--')
        plt.axis('equal')
        plt.title("Simulated traces (XY)")

        # Observed spots scatter (XY)
        plt.figure()
        plt.scatter(Xf[:, 1], Xf[:, 2], s=1)  # x = col 1, y = col 2
        th = np.linspace(0, 2*np.pi, 200)
        plt.plot(rnuc*np.cos(th), rnuc*np.sin(th), ls='--')
        plt.axis('equal')
        plt.title("Observed spots (XY)")

        # Neighbor distance histogram across consecutive rounds (using observed zxy back to xyz)
        R = Xf[:, -1].astype(int)  # iR
        XYZ = np.stack([Xf[:, 1], Xf[:, 2], Xf[:, 0]], axis=1)  # back to (x,y,z)
        dds = []
        delta = 1
        for i in np.unique(R):
            X1 = XYZ[R == i]
            X2 = XYZ[R == i + delta]
            if len(X1) and len(X2):
                dd, _ = KDTree(X1).query(X2)
                dds.extend(dd)
        if dds:
            plt.figure()
            plt.hist(dds, bins=100)
            plt.title("NN distances between rounds")

    return X, ps, Xf


