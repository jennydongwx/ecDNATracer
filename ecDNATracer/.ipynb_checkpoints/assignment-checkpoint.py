### 
def gather_distance_matrix(trace_fls, tr_type = 'Xtraces', nregs = 252,compute_mat=True):
    '''
    traces_all: N_traces x 252 x 6 ## z_um,x_um,y_um, logH,col, cell_id
    
    mats_all: N_traces x 252 x 252
    '''
    dic_header = {'z_um': 0, 'x_um': 1, 'y_um': 2, 'logH': 3, 'col': 4, 'R': 5, 'trace_id': 6}
    mats_all = []
    traces_all = []
    for fl in tqdm(trace_fls):
        Xtr =np.load(fl, allow_pickle = True)[tr_type]
        if len(Xtr) == 0:
            continue
        Xtr = np.concatenate(Xtr)
        cell_id = float(os.path.basename(fl).split('-th')[0].replace('cell',''))
        Xtr = np.concatenate([Xtr,[[cell_id]]*len(Xtr)],axis=-1)
        trace_id = Xtr[:,dic_header['trace_id']].astype(np.uint64)
        H_id = Xtr[:, dic_header['R']].astype(np.int64)
        ntraces = int(np.max(trace_id))+1

        traces = np.zeros([ntraces,nregs,6])+np.nan
        #trace_id
        traces[trace_id,H_id]=Xtr[:,[0,1,2,3,4, -1]] ## z_um,x_um,y_um, logH,col, cell_id
        traces_all.extend(traces) 
        if compute_mat:
            from scipy.spatial.distance import pdist,squareform
            mats = [squareform(pdist(tr))for tr in traces[:,:,:3]]
            mats_all+=mats
    traces_all = np.array(traces_all)
    mats_all = np.array(mats_all)
    return traces_all, mats_all

import numpy as np
from tqdm import tqdm

def filter_overlapping_traces_per_cell(traces_tracer, th_overlap=0.0001, min_cell_size=5500, verbose=True):
    """
    Filters overlapping traces per cell from a 3D array of traces.

    Parameters:
    - traces_tracer: array of shape (N, 252, D), last column should contain integer cell IDs
    - th_overlap: threshold above which traces are considered overlapping
    - min_cell_size: skip cells with more than this many traces (assumed bad or junk)
    - verbose: if True, prints how many traces are kept per cell

    Returns:
    - traces_f: list of arrays of filtered traces per cell
    """

    cell_id = np.nanmean(traces_tracer[:, :, -1], axis=1).astype(int)
    ucells = np.unique(cell_id)
    traces_f = []

    def length_trace(trace):
        return np.sum(~np.isnan(trace[:, 0]))

    for cell in tqdm(ucells, desc='Filtering cells'):
        traces_cell = traces_tracer[cell_id == cell]
        if len(traces_cell) < min_cell_size:
            dic_int = {}
            for i1 in np.arange(len(traces_cell)):
                for i2 in np.arange(i1):
                    tr1, tr2 = traces_cell[i1], traces_cell[i2]
                    valid_mask = ~(np.isnan(tr1[:, 0]) & np.isnan(tr2[:, 0]))
                    if np.sum(valid_mask) > 0:
                        fr = np.sum(np.all(tr1 == tr2, axis=-1)) / np.sum(valid_mask)
                        dic_int[(i1, i2)] = fr

            ints = np.array(list(dic_int.values()))
            if len(ints):
                remove = np.unique([
                    i1 if length_trace(traces_cell[i1]) < length_trace(traces_cell[i2]) else i2
                    for i1, i2 in dic_int
                    if dic_int[(i1, i2)] > th_overlap
                ])
                keep_traces = list(np.setdiff1d(np.arange(len(traces_cell)), remove))

                # Reconsider removed traces if they are low-overlap with all kept traces
                for r in remove:
                    all_cur_traces_int = []
                    for ik in keep_traces:
                        i1, i2 = max(r, ik), min(r, ik)
                        all_cur_traces_int.append(dic_int.get((i1, i2), 0))
                    if np.all(np.array(all_cur_traces_int) < th_overlap):
                        keep_traces.append(r)

                if verbose:
                    print(f'Cell {cell}: {len(keep_traces)} traces kept out of {len(traces_cell)}')

                traces_f.append(traces_cell[keep_traces])
                
    traces_ff = np.concatenate(traces_f)
    return traces_ff

import numpy as np
from scipy.optimize import linear_sum_assignment

# ------------------ your scoring function (vectorized) ------------------
def logw(x, gd=1, s1=0.085):
    """
    x  : distance in microns (np.ndarray or float)
    gd : genomic distance in units of 5 kb (np.ndarray or float)
    s1 : model parameter (default 0.085)
    Returns: log-weight (same shape as x and gd after broadcasting)
    """
    sigmasq = 0.025**2
    k = (s1*s1 - 2*sigmasq)  # scalar
    ssq = 2*sigmasq + k*gd   # can be vector
    xsq = x*x
    # log of 4*pi*x^2 / (2*pi*ssq)^(3/2)  -  x^2/(2*ssq)
    # guard against non-positive ssq due to pathological params
    ssq = np.maximum(ssq, 1e-12)
    return np.log(4*np.pi*xsq) - 1.5*np.log(2*np.pi*ssq) - xsq/(2*ssq)

# ------------------ genomic axis helpers ------------------
def _build_kb_axis():
    """
    Build cumulative genomic positions (kb) for indices 1..254 (inclusive)
    with special gaps:
      default neighbor gap = 5 kb
      73↔74 = 27 kb
      252↔253 = 50 kb
      253↔254 = 50 kb
    Returns:
      pos_kb: np.ndarray length 255; pos_kb[i] is kb position of locus i (i in 0..254; index 0 unused)
    """
    max_idx = 254
    gaps = np.full(max_idx + 1, 5.0)   # gaps[i] is gap between i and i+1
    gaps[73]  = 27.0
    gaps[252] = 50.0
    gaps[253] = 50.0
    pos_kb = np.zeros(max_idx + 1, dtype=float)
    for i in range(1, max_idx):
        pos_kb[i+1] = pos_kb[i] + gaps[i]
    return pos_kb

# ------------------ data extraction helpers ------------------
def _extract_trace_xyz_and_indices(Xtraces):
    """
    Xtraces: (M, 252, 6) with cols [z,x,y,logH,col,cell_id] in microns.
    Returns:
      xyz_list : list length M; each is (Lt,3) array of valid xyz per trace
      idx_list : list length M; each is (Lt,) array of genomic indices (1..252)
      n_valid  : np.ndarray length M; counts of valid loci per trace
    """
    M, N, _ = Xtraces.shape
    xyz_list, idx_list, n_valid = [], [], np.zeros(M, dtype=int)
    for t in range(M):
        coords = Xtraces[t, :, 0:3]         # z,x,y
        valid = np.all(np.isfinite(coords), axis=1)
        xyz = coords[valid]
        idx = (np.arange(1, N+1))[valid]
        xyz_list.append(xyz)
        idx_list.append(idx)
        n_valid[t] = xyz.shape[0]
    return xyz_list, idx_list, n_valid

def _anchors_from_matrix(A_mat, pix_size, cell_id=None):
    """
    A_mat: (Na, >=3) with z,x,y in cols 0..2; last col MAY be cell_id (optional).
    pix_size: scalar or length-3 (z,x,y) to convert px -> microns for anchors.
    cell_id: if provided, keep only rows where last column == cell_id.
    Returns:
      A_xyz_um: (Na_used, 3) anchors in microns
      sel_rows: indices into A_mat of the kept anchors
    """
    if A_mat is None or A_mat.size == 0:
        return np.empty((0,3)), np.array([], dtype=int)

    if A_mat.ndim != 2 or A_mat.shape[1] < 3:
        raise ValueError("Each anchors matrix must be (N, >=3) with z,x,y in columns 0..2.")

    mask = np.ones(A_mat.shape[0], dtype=bool)
    if cell_id is not None:
        mask &= (A_mat[:, -1] == cell_id)

    sel = np.where(mask)[0]
    if sel.size == 0:
        return np.empty((0,3)), sel

    xyz_pix = A_mat[sel, 0:3]
    ps = np.array(pix_size).reshape(-1)
    if ps.size == 1:
        A_xyz_um = xyz_pix * float(ps[0])
    elif ps.size == 3:
        A_xyz_um = xyz_pix * ps[None, :]
    else:
        raise ValueError("pix_size should be a scalar or a length-3 iterable (z,x,y).")
    return A_xyz_um, sel

# ------------------ core: mean log-score + uniqueness per set ------------------
def _assign_one_set_meanlog(
    set_id,                  # 73 or 253 or 254
    A_xyz_um,                # (Na,3) anchors (µm) for this set
    rows_sel,                # (Na,) indices in original anchors matrix
    Xtraces,                 # (M,252,6)
    xyz_list, idx_list, n_valid,
    pos_kb,                  # genomic kb positions
    Rmax_um=None,            # average distance gate; None => no gate
    score_fn=logw            # callable: (d_um, gd_units) -> log-weight
):
    """
    For one set, compute:
      - mean_logS: (Na, M) mean log-score over all non-NaN loci per trace
      - mean_D:    (Na, M) mean spatial distance over loci per trace
      - matches:   list of (a_idx, t_idx) after Hungarian (uniqueness) and avg-distance pruning
      - used_traces: sorted unique trace indices from matches
    """
    M = Xtraces.shape[0]
    Na = A_xyz_um.shape[0]

    # Precompute gd_units (Lt,) per trace for this set's anchor index
    anchor_kb = pos_kb[int(set_id)]
    gd_units_per_trace = []
    for t in range(M):
        if n_valid[t] == 0:
            gd_units_per_trace.append(np.empty((0,), dtype=float))
            continue
        kb_t = pos_kb[idx_list[t]]
        gd_kb = np.abs(kb_t - anchor_kb)      # (Lt,)
        gd_units_per_trace.append(gd_kb / 5.0)

    # Allocate matrices
    mean_logS = np.full((Na, M), -np.inf, dtype=float)
    mean_D    = np.full((Na, M),  np.inf, dtype=float)

    # Fill matrices
    for a in range(Na):
        a_xyz = A_xyz_um[a]  # (3,)
        for t in range(M):
            Lt = n_valid[t]
            if Lt == 0:
                continue
            # distances to all valid loci of trace t
            diffs = xyz_list[t] - a_xyz    # (Lt,3)
            d_vec = np.linalg.norm(diffs, axis=1)  # (Lt,)
            gd_vec = gd_units_per_trace[t]         # (Lt,)
            # per-locus log-score
            lw = score_fn(d_vec, gd_vec)          # (Lt,)
            # aggregate (all loci)
            mean_logS[a, t] = np.mean(lw)
            mean_D[a, t]    = np.mean(d_vec)

    # Average-distance gate: invalidate pairs with mean_D > Rmax_um
    if Rmax_um is not None:
        bad = mean_D > float(Rmax_um)
        mean_logS[bad] = -np.inf

    # Hungarian: maximize mean_logS  <=>  minimize cost = -mean_logS
    big = 1e12
    cost = np.where(np.isfinite(mean_logS), -mean_logS, big)
    if Na == 0 or M == 0:
        matches, used_traces = [], []
    else:
        rows, cols = linear_sum_assignment(cost)
        matches = []
        for a_idx, t_idx in zip(rows, cols):
            # accept only if finite and (optionally) passes Rmax gate
            if not np.isfinite(mean_logS[a_idx, t_idx]):
                continue
            if Rmax_um is not None and not np.isfinite(mean_D[a_idx, t_idx]):
                continue
            if Rmax_um is not None and mean_D[a_idx, t_idx] > float(Rmax_um):
                continue
            matches.append((int(a_idx), int(t_idx)))

        used_traces = sorted({t for (_, t) in matches})

    result = {
        "anchor_rows": rows_sel,
        "A_xyz_um": A_xyz_um,
        "mean_logS": mean_logS,
        "mean_D": mean_D,
        "matches": matches,
        "used_trace_indices": np.array(used_traces, dtype=int)
    }
    return result

# ------------------ PUBLIC API #1: main assignment (logw-based) ------------------
def assign_traces_logw_per_cell(
    Xtraces,               # (M,252,6) microns; cols: z,x,y,logH,col,cell_id
    anchors_pick,          # list [A73, A253, A254]; each (Na, >=3) in pixels; last col may be cell_id
    pix_size,              # scalar or (z,x,y)
    cell_id=None,          # optional per-cell filter for anchors
    Rmax_um=None,          # average-distance gate (mean distance over loci)
    score_fn=logw          # callable(d_um, gd_units) -> log-weight
):
    """
    Per set (73, 253, 254), compute mean log-scores over all non-NaN loci,
    enforce one-to-one (anchor ↔ trace) via Hungarian (max total score),
    prune by average-distance gate (mean(d) ≤ Rmax_um),
    and return the per-set trace selections + a rich info dict.

    Returns:
      per_set_arrays: dict {
          'Xtraces_chrom_73'  : (M_sub,252,6),
          'Xtraces_chrom_253' : (M_sub,252,6),
          'Xtraces_chrom_254' : (M_sub,252,6),
      }
      info: dict with per-set fields including mean_logS, mean_D, matches, used_trace_indices.
    """
    if Xtraces.ndim != 3 or Xtraces.shape[1] != 252 or Xtraces.shape[2] < 3:
        raise ValueError("Xtraces must be (M,252,>=3) with [z,x,y,...] in microns.")
    if not isinstance(anchors_pick, (list, tuple)) or len(anchors_pick) != 3:
        raise ValueError("anchors_pick must be [X73, X253, X254].")

    # Extract per-trace loci
    xyz_list, idx_list, n_valid = _extract_trace_xyz_and_indices(Xtraces)
    M = Xtraces.shape[0]

    # Genomic axis
    pos_kb = _build_kb_axis()

    # Anchors per set (px->µm, optional per-cell filter)
    A73_um, rows73   = _anchors_from_matrix(anchors_pick[0], pix_size, cell_id=cell_id)
    A253_um, rows253 = _anchors_from_matrix(anchors_pick[1], pix_size, cell_id=cell_id)
    A254_um, rows254 = _anchors_from_matrix(anchors_pick[2], pix_size, cell_id=cell_id)

    # Per-set assignments using mean log-score + Hungarian
    res73  = _assign_one_set_meanlog(73,  A73_um,  rows73,  Xtraces, xyz_list, idx_list, n_valid, pos_kb, Rmax_um, score_fn)
    res253 = _assign_one_set_meanlog(253, A253_um, rows253, Xtraces, xyz_list, idx_list, n_valid, pos_kb, Rmax_um, score_fn)
    res254 = _assign_one_set_meanlog(254, A254_um, rows254, Xtraces, xyz_list, idx_list, n_valid, pos_kb, Rmax_um, score_fn)

    # Slice per-set arrays
    used73  = res73["used_trace_indices"]
    used253 = res253["used_trace_indices"]
    used254 = res254["used_trace_indices"]

    Xtraces_chrom_73  = Xtraces[used73,  :, :] if used73.size  else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    Xtraces_chrom_253 = Xtraces[used253, :, :] if used253.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    Xtraces_chrom_254 = Xtraces[used254, :, :] if used254.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))

    per_set_arrays = {
        "Xtraces_chrom_73":  Xtraces_chrom_73,
        "Xtraces_chrom_253": Xtraces_chrom_253,
        "Xtraces_chrom_254": Xtraces_chrom_254,
    }

    info = {
        "per_set": {
            73:  res73,
            253: res253,
            254: res254,
        },
        # (Optional) easy access to matrix shapes:
        "meta": {
            "M_traces": int(M),
            "Rmax_um": None if Rmax_um is None else float(Rmax_um),
        }
    }
    return per_set_arrays, info

# ------------------ PUBLIC API #2: intersections + optional save ------------------
def build_trace_intersections_and_save(
    Xtraces, info, save_npz_path=None
):
    """
    From the 'info' produced by assign_traces_logw_per_cell, build:
      - singles:  Xtraces_chrom_73, Xtraces_chrom_253, Xtraces_chrom_254
      - pairs:    Xtraces_chrom_inter_73_253, Xtraces_chrom_inter_73_254, Xtraces_chrom_inter_253_254
      - triple:   Xtraces_chrom_inter_73_253_254
      - union:    Xtraces_inter_any_two  (union of all pairwise intersections)

    If save_npz_path is provided, saves all arrays **and** the `info` dict into a single .npz.
    (Loading requires `allow_pickle=True` and `.item()` for the info dict.)
    """
    import numpy as np

    # used indices per set
    idx73  = np.array(sorted(info["per_set"][73]["used_trace_indices"].tolist()), dtype=int)
    idx253 = np.array(sorted(info["per_set"][253]["used_trace_indices"].tolist()), dtype=int)
    idx254 = np.array(sorted(info["per_set"][254]["used_trace_indices"].tolist()), dtype=int)

    # singles
    X_chrom_73  = Xtraces[idx73,  :, :] if idx73.size  else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    X_chrom_253 = Xtraces[idx253, :, :] if idx253.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    X_chrom_254 = Xtraces[idx254, :, :] if idx254.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))

    # pairwise intersections
    I_73_253  = np.array(sorted(set(idx73)  & set(idx253)), dtype=int)
    I_73_254  = np.array(sorted(set(idx73)  & set(idx254)), dtype=int)
    I_253_254 = np.array(sorted(set(idx253) & set(idx254)), dtype=int)

    X_inter_73_253  = Xtraces[I_73_253,  :, :] if I_73_253.size  else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    X_inter_73_254  = Xtraces[I_73_254,  :, :] if I_73_254.size  else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    X_inter_253_254 = Xtraces[I_253_254, :, :] if I_253_254.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))

    # triple intersection
    I_73_253_254 = np.array(sorted(set(idx73) & set(idx253) & set(idx254)), dtype=int)
    X_inter_73_253_254 = Xtraces[I_73_253_254, :, :] if I_73_253_254.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))

    # union of any two
    I_any_two = np.unique(np.concatenate([I_73_253, I_73_254, I_253_254])) if (
        I_73_253.size or I_73_254.size or I_253_254.size
    ) else np.array([], dtype=int)
    X_any_two = Xtraces[I_any_two, :, :] if I_any_two.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))

    selection_dict = {
        "Xtraces_chrom_73": X_chrom_73,
        "Xtraces_chrom_253": X_chrom_253,
        "Xtraces_chrom_254": X_chrom_254,
        "Xtraces_chrom_inter_73_253": X_inter_73_253,
        "Xtraces_chrom_inter_73_254": X_inter_73_254,
        "Xtraces_chrom_inter_253_254": X_inter_253_254,
        "Xtraces_chrom_inter_73_253_254": X_inter_73_253_254,
        "Xtraces_inter_any_two": X_any_two,
    }
    indices_dict = {
        "Xtraces_chrom_73": idx73,
        "Xtraces_chrom_253": idx253,
        "Xtraces_chrom_254": idx254,
        "Xtraces_chrom_inter_73_253": I_73_253,
        "Xtraces_chrom_inter_73_254": I_73_254,
        "Xtraces_chrom_inter_253_254": I_253_254,
        "Xtraces_chrom_inter_73_253_254": I_73_253_254,
        "Xtraces_inter_any_two": I_any_two,
    }

    if save_npz_path is not None:
        # Save arrays AND info dict together
        to_save = dict(selection_dict)
        to_save["info"] = info  # will be pickled inside the npz
        np.savez_compressed(save_npz_path, **to_save)

    return selection_dict, indices_dict


import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import List, Dict, Tuple

def build_superpoints_triplets_then_new_pairs_from_unused(
    info: dict,
    thresh_um: float = 2.0,
    triplet_score: str = "sum_pair_dists",   # or "max_pair_dist"
) -> Tuple[List[Dict[int, int]], dict]:
    """
    Policy:
      1) Select disjoint 3-point SPs (73,253,254) first (all three pairwise dists ≤ thresh_um).
      2) Then add 2-point SPs (73-253, 73-254, 253-254) using ONLY anchors that were NOT used
         in any selected triplet. (Edges of triplets are implicitly excluded.)
      3) Pair matching per pair-type uses Hungarian; each anchor used at most once in that type.

    Returns:
      superpoints: [triplets..., new_pairs...]
      qc: counts & basic stats
    """
    per = info["per_set"]
    A73  = per.get(73,  {}).get("A_xyz_um", np.empty((0,3)))
    A253 = per.get(253, {}).get("A_xyz_um", np.empty((0,3)))
    A254 = per.get(254, {}).get("A_xyz_um", np.empty((0,3)))

    N73, N253, N254 = A73.shape[0], A253.shape[0], A254.shape[0]
    superpoints: List[Dict[int, int]] = []

    # ---- helpers ----
    def _pdist(A, B):
        if A.size == 0 or B.size == 0:
            return np.empty((A.shape[0], B.shape[0]))
        diffs = A[:, None, :] - B[None, :, :]
        return np.linalg.norm(diffs, axis=2)

    def _pair_matching_remaining(A_coords, B_coords, thresh, allowA, allowB):
        """
        Hungarian per pair-type on remaining (allow*) anchors only.
        Returns list of matched pairs (iA, iB). Each node used at most once.
        """
        idxA = np.where(allowA)[0]
        idxB = np.where(allowB)[0]
        if idxA.size == 0 or idxB.size == 0:
            return []

        D = _pdist(A_coords[idxA], B_coords[idxB])
        if D.size == 0:
            return []

        big = 1e6
        cost = D.copy()
        cost[D > thresh] = big

        # pad to square for Hungarian
        nA, nB = cost.shape
        if nA > nB:
            pad = np.full((nA, nA - nB), big)
            cost_mat = np.hstack([cost, pad])
            cols_are_real = np.array([True]*nB + [False]*(nA-nB))
        elif nB > nA:
            pad = np.full((nB - nA, nB), big)
            cost_mat = np.vstack([cost, pad])
            cols_are_real = np.array([True]*nB)
        else:
            cost_mat = cost
            cols_are_real = np.array([True]*cost.shape[1])

        rows, cols = linear_sum_assignment(cost_mat)
        matches = []
        for r, c in zip(rows, cols):
            if r < nA and c < cost.shape[1] and cols_are_real[c]:
                if cost[r, c] < big:
                    iA = int(idxA[r])
                    iB = int(idxB[c])
                    matches.append((iA, iB))
        return matches

    # ---- distances & adjacency ----
    D_73_253  = _pdist(A73,  A253)  if (N73 and N253) else np.empty((N73, N253))
    D_73_254  = _pdist(A73,  A254)  if (N73 and N254) else np.empty((N73, N254))
    D_253_254 = _pdist(A253, A254)  if (N253 and N254) else np.empty((N253, N254))

    A_73_253  = (D_73_253  <= thresh_um) if D_73_253.size  else np.zeros((N73, N253),  dtype=bool)
    A_73_254  = (D_73_254  <= thresh_um) if D_73_254.size  else np.zeros((N73, N254),  dtype=bool)
    A_253_254 = (D_253_254 <= thresh_um) if D_253_254.size else np.zeros((N253, N254), dtype=bool)

    # ---- 1) enumerate triplet candidates & select disjoint set ----
    triplet_candidates = []  # (score, i, j, k)
    if N73 and N253 and N254:
        for i in range(N73):
            js = np.where(A_73_253[i, :])[0]
            ks = np.where(A_73_254[i, :])[0]
            if js.size == 0 or ks.size == 0:
                continue
            for j in js:
                ks2 = ks[A_253_254[j, ks]]
                for k in ks2:
                    d1 = D_73_253[i, j]
                    d2 = D_73_254[i, k]
                    d3 = D_253_254[j, k]
                    score = max(d1, d2, d3) if triplet_score == "max_pair_dist" else (d1 + d2 + d3)
                    triplet_candidates.append((score, i, j, k))

    triplet_candidates.sort(key=lambda x: x[0])
    used73  = np.zeros(N73,  dtype=bool)
    used253 = np.zeros(N253, dtype=bool)
    used254 = np.zeros(N254, dtype=bool)

    selected_triplets = []
    for score, i, j, k in triplet_candidates:
        if used73[i] or used253[j] or used254[k]:
            continue
        selected_triplets.append((i, j, k))
        used73[i] = used253[j] = used254[k] = True

    # append triplets first
    for (i, j, k) in selected_triplets:
        superpoints.append({73: i, 253: j, 254: k})

    # ---- 2) add NEW pairs ONLY from anchors not used in any triplet ----
    # Remaining-allowed masks per set:
    allow73  = ~used73
    allow253 = ~used253
    allow254 = ~used254

    pairs_new_counts = {"73_253": 0, "73_254": 0, "253_254": 0}

    # 73-253
    if N73 and N253:
        matches = _pair_matching_remaining(A73, A253, thresh_um, allow73, allow253)
        # use-once per type (the matcher already enforces that on the remaining subset)
        for i, j in matches:
            if A_73_253[i, j] and allow73[i] and allow253[j]:
                superpoints.append({73: i, 253: j})
                allow73[i] = False
                allow253[j] = False
                pairs_new_counts["73_253"] += 1

    # 73-254
    if N73 and N254:
        matches = _pair_matching_remaining(A73, A254, thresh_um, allow73, allow254)
        for i, k in matches:
            if A_73_254[i, k] and allow73[i] and allow254[k]:
                superpoints.append({73: i, 254: k})
                allow73[i] = False
                allow254[k] = False
                pairs_new_counts["73_254"] += 1

    # 253-254
    if N253 and N254:
        matches = _pair_matching_remaining(A253, A254, thresh_um, allow253, allow254)
        for j, k in matches:
            if A_253_254[j, k] and allow253[j] and allow254[k]:
                superpoints.append({253: j, 254: k})
                allow253[j] = False
                allow254[k] = False
                pairs_new_counts["253_254"] += 1

    qc = {
        "thresh_um": float(thresh_um),
        "n73": N73, "n253": N253, "n254": N254,
        "n_triplets_candidate": len(triplet_candidates),
        "n_triplets_selected": len(selected_triplets),
        "n_pairs_new": pairs_new_counts,
    }
    return superpoints, qc
import numpy as np
from scipy.optimize import linear_sum_assignment
from typing import Optional, List, Dict

def _ensure_minD(info: dict, Xtraces: np.ndarray) -> dict:
    """
    Ensure info['per_set'][sid]['min_D'] exists for sid in {73,253,254}.
    min_D[a, t] = min over loci L of || anchor_a - trace_t[L] ||_2 (µm), ignoring NaNs.
    """
    per = info["per_set"]
    # traces: (M, 252, 6) with columns [z, x, y, logH, col, cell_id] in µm
    Z = Xtraces[:, :, 0]; X = Xtraces[:, :, 1]; Y = Xtraces[:, :, 2]
    M, L = Z.shape
    T = np.stack([Z, X, Y], axis=-1)  # (M, L, 3)

    for sid in (73, 253, 254):
        ps = per.get(sid, {})
        A = ps.get("A_xyz_um", None)   # (Na, 3)
        if A is None or A.size == 0:
            per.setdefault(sid, {})["min_D"] = np.empty((0, M))
            continue
        if "min_D" in ps and ps["min_D"].shape == (A.shape[0], M):
            continue

        Na = A.shape[0]
        minD = np.full((Na, M), np.inf, dtype=float)
        for a_idx in range(Na):
            a = A[a_idx]                # (3,)
            dists = np.linalg.norm(T - a, axis=-1)  # (M, L)
            with np.errstate(invalid="ignore"):
                md = np.nanmin(dists, axis=1)       # (M,)
            md[~np.isfinite(md)] = np.inf
            minD[a_idx, :] = md
        per[sid]["min_D"] = minD
    info["per_set"] = per
    return info

def build_trace_intersections_and_save_joint(
    Xtraces: np.ndarray,
    info: dict,
    superpoints: List[Dict[int, int]],
    save_npz_path: Optional[str] = None,
    # --- combined gating knobs ---
    Rmax_min_um: Optional[float] = None,     # gate on min_D ≤ Rmax_min_um
    Rmax_mean_um: Optional[float] = None,    # gate on mean_D ≤ Rmax_mean_um
    gate_logic: str = "and",                 # "and" (default) or "or"
    # --- legacy/back-compat (ignored if either Rmax_* provided) ---
    gate_mode: str = "mean",                 # "mean" or "min"; used only if both Rmax_* are None
    topk_frac: float = 0.1,                  # reserved for future "topk_mean"
    # --- assignment knob ---
    unassign_below: Optional[float] = None   # if set, ASPs with joint S < threshold can go to dummy
):
    """
    Joint (ASP-based) intersections with combined distance gating and penalized dummy columns.

    Saves:
      - Xtraces_chrom_73 / _253 / _254 (singles via used_trace_indices you provided)
      - Intersections: _73_253, _73_254, _253_254, _73_253_254, and Xtraces_inter_any_two
      - 'info' and 'info_joint'
    """
    # ---------- resolve thresholds ----------
    meta_R = info.get("meta", {}).get("Rmax_um", None)
    if Rmax_min_um is None and Rmax_mean_um is None and meta_R is not None:
        if (gate_mode or "").lower() == "min":
            Rmax_min_um = float(meta_R)
        else:
            Rmax_mean_um = float(meta_R)

    use_min_gate  = (Rmax_min_um  is not None)
    use_mean_gate = (Rmax_mean_um is not None)

    if use_min_gate:
        _ensure_minD(info, Xtraces)

    M = Xtraces.shape[0]
    A = len(superpoints)
    per = info["per_set"]
    for sid in (73, 253, 254):
        per.setdefault(sid, {})
        per[sid].setdefault("mean_logS", np.empty((0, M)))
        per[sid].setdefault("mean_D",    np.empty((0, M)))
        per[sid].setdefault("min_D",     np.empty((0, M)))  # may remain empty if not used

    # ---------- gate helper (combined) ----------
    def _passes_gate(set_id: int, anchor_idx: int) -> np.ndarray:
        if not (use_min_gate or use_mean_gate):
            return np.ones(M, dtype=bool)

        mmin  = None
        mmean = None
        if use_min_gate:
            minD = per[set_id]["min_D"]
            mmin = (minD[anchor_idx, :] <= float(Rmax_min_um)) if minD.shape[0] > anchor_idx else np.zeros(M, bool)
        if use_mean_gate:
            meanD = per[set_id]["mean_D"]
            mmean = (meanD[anchor_idx, :] <= float(Rmax_mean_um)) if meanD.shape[0] > anchor_idx else np.zeros(M, bool)

        if use_min_gate and use_mean_gate:
            return (mmin & mmean) if (gate_logic.lower() == "and") else (mmin | mmean)
        elif use_min_gate:
            return mmin
        else:
            return mmean

    # ---------- joint score matrix S (A x M) ----------
    S = np.full((A, M), -np.inf, dtype=float)
    asp_list = [{"sets": tuple(sorted(sp.keys())), "anchors": dict(sp)} for sp in superpoints]

    for a_idx, asp in enumerate(superpoints):
        joint = np.zeros(M, dtype=float)
        feasible = np.ones(M, dtype=bool)
        for sid, anchor_idx in asp.items():
            mS = per[sid]["mean_logS"]
            if anchor_idx < 0 or anchor_idx >= mS.shape[0]:
                feasible[:] = False
                break
            joint += mS[anchor_idx, :]
            feasible &= _passes_gate(sid, anchor_idx)
        S[a_idx, feasible] = joint[feasible]

    # ---------- optional: unassign below threshold ----------
    mask_bad = (S < float(unassign_below)) if (unassign_below is not None) else np.zeros_like(S, dtype=bool)

    # ---------- penalized dummy columns ----------
    big = 1e12
    cost_real = np.where(np.isfinite(S) & (~mask_bad), -S, big)
    finite_costs = cost_real[np.isfinite(cost_real)]
    DUMMY_PENALTY = float(np.max(finite_costs) + 1.0) if finite_costs.size else 1e9
    dummy = np.full((A, A), DUMMY_PENALTY, dtype=float) if A > 0 else np.zeros((0, 0), dtype=float)
    cost = np.hstack([cost_real, dummy]) if A > 0 else cost_real

    # ---------- Hungarian assignment ----------
    matches = []
    if A > 0 and cost.size > 0:
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if c < M and np.isfinite(S[r, c]) and not mask_bad[r, c]:
                matches.append((int(r), int(c)))

    # ---------- bucket results ----------
    combo_keys = {
        frozenset((73, 253)): "Xtraces_chrom_inter_73_253",
        frozenset((73, 254)): "Xtraces_chrom_inter_73_254",
        frozenset((253, 254)): "Xtraces_chrom_inter_253_254",
        frozenset((73, 253, 254)): "Xtraces_chrom_inter_73_253_254",
    }
    combo_to_indices = {k: set() for k in combo_keys.keys()}
    match_info = []

    for asp_idx, t_idx in matches:
        asp = superpoints[asp_idx]
        sets_fs = frozenset(asp.keys())
        if sets_fs in combo_to_indices:
            combo_to_indices[sets_fs].add(t_idx)

        per_set_breakdown = {}
        joint_score = float(S[asp_idx, t_idx])
        for sid, anchor_idx in asp.items():
            per_set_breakdown[int(sid)] = {
                "anchor_idx": int(anchor_idx),
                "mean_logS": float(per[sid]["mean_logS"][anchor_idx, t_idx]) if per[sid]["mean_logS"].size else np.nan,
                "mean_D":    float(per[sid]["mean_D"][anchor_idx, t_idx])    if per[sid]["mean_D"].size    else np.nan,
                "min_D":     float(per[sid]["min_D"][anchor_idx, t_idx])     if per[sid]["min_D"].size     else np.nan,
            }
        match_info.append({
            "asp_index": asp_idx,
            "trace_idx": t_idx,
            "sets": tuple(sorted(asp.keys())),
            "joint_score": joint_score,
            "per_set": per_set_breakdown,
        })

    def _slice(indices_set):
        if not indices_set:
            return np.empty((0, Xtraces.shape[1], Xtraces.shape[2])), np.array([], dtype=int)
        idx = np.array(sorted(indices_set), dtype=int)
        return Xtraces[idx, :, :], idx

    X_73_253, idx_73_253 = _slice(combo_to_indices[frozenset((73, 253))])
    X_73_254, idx_73_254 = _slice(combo_to_indices[frozenset((73, 254))])
    X_253_254, idx_253_254 = _slice(combo_to_indices[frozenset((253, 254))])
    X_73_253_254, idx_73_253_254 = _slice(combo_to_indices[frozenset((73, 253, 254))])

    idx_any_two = np.unique(
        np.concatenate([idx_73_253, idx_73_254, idx_253_254])
    ) if (idx_73_253.size or idx_73_254.size or idx_253_254.size) else np.array([], dtype=int)
    X_any_two = Xtraces[idx_any_two, :, :] if idx_any_two.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))

    # ---------- singles from per-set used_trace_indices (your exact snippet) ----------
    idx73  = np.array(sorted(info["per_set"][73].get("used_trace_indices", []).tolist()),  dtype=int) \
             if "used_trace_indices" in info["per_set"][73] else np.array([], dtype=int)
    idx253 = np.array(sorted(info["per_set"][253].get("used_trace_indices", []).tolist()), dtype=int) \
             if "used_trace_indices" in info["per_set"][253] else np.array([], dtype=int)
    idx254 = np.array(sorted(info["per_set"][254].get("used_trace_indices", []).tolist()), dtype=int) \
             if "used_trace_indices" in info["per_set"][254] else np.array([], dtype=int)

    X_chrom_73  = Xtraces[idx73,  :, :] if idx73.size  else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    X_chrom_253 = Xtraces[idx253, :, :] if idx253.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))
    X_chrom_254 = Xtraces[idx254, :, :] if idx254.size else np.empty((0, Xtraces.shape[1], Xtraces.shape[2]))

    selection_dict = {
        "Xtraces_chrom_73": X_chrom_73,
        "Xtraces_chrom_253": X_chrom_253,
        "Xtraces_chrom_254": X_chrom_254,
        "Xtraces_chrom_inter_73_253": X_73_253,
        "Xtraces_chrom_inter_73_254": X_73_254,
        "Xtraces_chrom_inter_253_254": X_253_254,
        "Xtraces_chrom_inter_73_253_254": X_73_253_254,
        "Xtraces_inter_any_two": X_any_two,
    }
    indices_dict = {
        "Xtraces_chrom_inter_73_253": idx_73_253,
        "Xtraces_chrom_inter_73_254": idx_73_254,
        "Xtraces_chrom_inter_253_254": idx_253_254,
        "Xtraces_chrom_inter_73_253_254": idx_73_253_254,
        "Xtraces_inter_any_two": idx_any_two,
    }

    info_joint = {
        "Rmax_min_um": Rmax_min_um,
        "Rmax_mean_um": Rmax_mean_um,
        "gate_logic": gate_logic,
        "legacy_gate_mode": gate_mode,
        "topk_frac": topk_frac,
        "unassign_below": unassign_below,
        "asp_list": asp_list,
        "S": S,
        "matches": match_info,
        "used_trace_indices": np.array(sorted({m["trace_idx"] for m in match_info}), dtype=int),
        "by_combo": {
            "73_253": idx_73_253,
            "73_254": idx_73_254,
            "253_254": idx_253_254,
            "73_253_254": idx_73_253_254,
            "any_two": idx_any_two,
        }
    }

    if save_npz_path is not None:
        to_save = dict(selection_dict)
        to_save["info"] = info
        to_save["info_joint"] = info_joint
        np.savez_compressed(save_npz_path, **to_save)

    return selection_dict, indices_dict, info_joint
