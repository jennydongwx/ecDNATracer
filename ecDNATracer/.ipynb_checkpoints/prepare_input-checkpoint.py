import os
import numpy as np
import glob
from tqdm import tqdm
from scipy.spatial import KDTree

### -------------------
### compute drift
### -------------------
def get_best_translation_pointsV2(fl,fl_ref,save_folder,mer_folder, set_,resc=5,th=4):
    
    obj = get_dapi_features(fl,save_folder,set_)
    obj_ref = get_dapi_features(fl_ref,mer_folder,set_)
    tzxyf,tzxy_plus,tzxy_minus,N_plus,N_minus = np.array([0,0,0]),np.array([0,0,0]),np.array([0,0,0]),0,0
    if (len(obj.Xh_plus)>0) and (len(obj_ref.Xh_plus)>0):
        X = obj.Xh_plus#[:,:3]
        X_ref = obj_ref.Xh_plus#[:,:3]
        X = X[X[:,-1]>th][:,:3]
        X_ref = X_ref[X_ref[:,-1]>th][:,:3]
        tzxy_plus,N_plus = get_best_translation_points(X,X_ref,resc=resc,return_counts=True)
    if (len(obj.Xh_minus)>0) and (len(obj_ref.Xh_minus)>0):
        X = obj.Xh_minus#[:,:3]
        X_ref = obj_ref.Xh_minus#[:,:3]
        X = X[X[:,-1]>th][:,:3]
        X_ref = X_ref[X_ref[:,-1]>th][:,:3]
        tzxy_minus,N_minus = get_best_translation_points(X,X_ref,resc=resc,return_counts=True)
    if np.max(np.abs(tzxy_minus-tzxy_plus))<=2:
        tzxyf = -(tzxy_plus*N_plus+tzxy_minus*N_minus)/(N_plus+N_minus)
    else:
        tzxyf = -[tzxy_plus,tzxy_minus][np.argmax([N_plus,N_minus])]
    return [tzxyf,tzxy_plus,tzxy_minus,N_plus,N_minus]

def compute_drift_DNA(save_folder,fov,all_flds,mer_folder, set_ = '', redo=False,gpu=True):
    drift_fl = save_folder+os.sep+'driftNew_'+fov.split('.')[0]+'--'+set_+'.pkl'
    ref_drift_fl = mer_folder+os.sep+'driftNew_'+fov.split('.')[0]+'--'+set_+'.pkl'
    print(f'Saving to {drift_fl}')
  
    if not os.path.exists(drift_fl):
        newdrifts = []
        ## load from existing file
        _, _, _,fl_ref = np.load(ref_drift_fl,allow_pickle=True)
        print(fl_ref)
        fls = [fld+os.sep+fov for fld in all_flds]
        for fl in fls:
            drft = get_best_translation_pointsV2(fl,fl_ref,save_folder,mer_folder, set_,resc=5)
            print(drft)
            newdrifts.append(drft)
        pickle.dump([newdrifts,all_flds,fov,fl_ref],open(drift_fl,'wb'))

### -------------------
### compute drift
### -------------------
def get_maxH_for_XF(XF, subsample = 50):
    cells = XF[:,-1].astype(int)
    ucells = np.unique(cells)
    if len(ucells) < subsample:
        subsample = len(ucells)
    ucells_sub = np.random.choice(ucells,size = subsample, replace = False)
    Rs = XF[:,-3].astype(int)
    uRs = np.unique(Rs)
    cols = XF[:,-4].astype(int)
    ucols = np.unique(cols)
    maxH = []
    for uR in tqdm(uRs):
        isR = (Rs==uR)
        XF_ = XF[isR]
        maxH_ = []
        for ucell in ucells_sub:
            iscell = cells[isR]==ucell
            if np.sum(iscell):
                h_ = XF_[iscell][:,-5]
                h__ = np.sort(h_)
                max_ = np.median(h__[-5:])
                min_ = np.median(h__[:5])
                std_ = np.std(h__[:])
                maxH_.append([max_,min_,std_])
        maxH.append(maxH_)
    maxH = np.array(maxH)
    medh = np.median(maxH,axis=1)
    return medh,uRs

def get_htag(fl): return os.path.basename(fl).split('--')[1]
def is_chr(fl): return ('R' in get_htag(fl)) and ('_' in get_htag(fl)) # check if chromatin data of type H*R, different than RNA data which is H*Q* -exons or H*I* - introns
def get_hindex(fl): return int(get_htag(fl).replace('_','').split('R')[0][1:])
def get_icol(fl): return int(fl.split('--col')[-1].split('_')[0])
def get_R(fl):
    htag = get_htag(fl)
    Rs = np.array(htag.split('R')[-1].split('_'),dtype=int)
    icol = get_icol(fl)
    return Rs[icol]
def flip_P4_color(icol, R):
    import pickle
    fl = "C:/GBM39/design/FFBBDNA_252color-dic_hyb_color.pkl"
    with open(fl, 'rb') as file:
        dic_hyb_color = pickle.load(file)
    icol_ = dic_hyb_color[R]
    if icol_ != icol: print(f'color mismatch detected in R{R}')
    
    return icol_, R
def get_dic_fits_chr(ordered_fits_chr, ifov = None):
    # get fov from file
    if ifov is None:
        ifov = int(os.path.basename(ordered_fits_chr[0]).split('--')[0].split('__')[-1])
    ## use later batch for ifov > 50
    if ifov >=50:
        dic_fits_chr = {get_R(fl): fl for fl in ordered_fits_chr}
    else:
        ## use first batch for the first FOVs
        dic_fits_chr = {}
        for fl in ordered_fits_chr:
            R = get_R(fl)
            if R in dic_fits_chr.keys():
                if (R < 19) & (R > 0): continue ### keep the first round for R1-18
            dic_fits_chr[R] = fl
    return dic_fits_chr
def calc_color_matrix(x,y,order=2):
    """This gives a quadratic color transformation (in matrix form)
    x is Nx3 vector of positions in the reference channel (typically cy5)
    y is the Nx3 vector of positions in another channel (i.e. cy7)
    return m_ a 3x7 matrix which when multipled with x,x**2,1 returns y-x
    This m_ is indended to be used with apply_colorcor
    """ 
    x_ = np.array(y)# ref zxy
    y_ = np.array(x)-x_# dif zxy
    # get a list of exponents
    exps = []
    for p in range(order+1):
        for i in range(p+1):
            for j in range(p+1):
                if i+j<=p:
                    exps.append([i,j,p-i-j])
    # construct A matrix
    A = np.zeros([len(x_),len(exps)])
    for iA,(ix,iy,iz) in enumerate(exps):
        s = (x_[:,0]**ix*x_[:,1]**iy*x_[:,2]**iz)
        A[:,iA]=s
    m_ = [np.linalg.lstsq(A, y_[:,iy])[0] for iy in range(len(x_[0]))]
    m_=np.array(m_)
    return m_
    
def apply_colorcor(x,m=None):
    """This applies chromatic abberation correction to order 2
    x is a Nx3 vector of positions (typically 750(-->647))
    m is a matrix computed by function calc_color_matrix
    y is the corrected vector in another channel"""
    if m is None:
        return x
    exps = []
    order_max=10
    for p in range(order_max+1):
        for i in range(p+1):
            for j in range(p+1):
                if i+j<=p:
                    exps.append([i,j,p-i-j])
    #find the order
    mx,my = m.shape
    order = int((my-1)/mx)
    assert(my<len(exps))
    x_ = np.array(x)
    # construct A matrix
    exps = exps[:my]
    A = np.zeros([len(x_),len(exps)])
    for iA,(ix,iy,iz) in enumerate(exps):
        s = (x_[:,0]**ix*x_[:,1]**iy*x_[:,2]**iz)
        A[:,iA]=s
    diff = [np.dot(A,m_) for m_ in m]
    return x_+np.array(diff).T
    
import re
def get_XH_colorflip_chromabb(dic_fits_chr,dic_drifts,th_h=0,th_cor=0.4,chrm_fl=None,
                              dic_hyb_col_fl = "C:/GBM39/design/FFBBDNA_252color-dic_hyb_color.pkl",
                             Rmin = 1, Rmax = 252):
    XH = []
    for R in tqdm(list(dic_fits_chr.keys())):
        if (R > Rmax) or (R < Rmin):
            continue
        save_fl = dic_fits_chr[R]
        ## get the correct color here
        import pickle
        with open(dic_hyb_col_fl, 'rb') as file:
            dic_hyb_color = pickle.load(file)
        icol = dic_hyb_color[R]#get_icol(save_fl)
        save_fl = re.sub(r'--col\d', f'--col{icol}', save_fl)
        Xh = np.load(save_fl,allow_pickle=True)['Xh']
        # print(save_fl)
        # print(rf'R = {R}, XH ={len(Xh)}')
        # if len(Xh.shape) & (len(Xh) > 0):
        if len(Xh) > 0:
            Xh = Xh[Xh[:,-1]>th_h]
            Xh = Xh[Xh[:,-2]>th_cor]
            if len(Xh):
                tzxy = dic_drifts[get_htag(save_fl)]
                ### apply chrom abberation
                if chrm_fl is not None:
                    Ms = pickle.load(open(chrm_fl,'rb'))['Ms']
                    M = Ms[icol]
                    Xh[:,:3] = apply_colorcor(Xh[:,:3],m=M)
                
                Xh[:,:3]+=tzxy# drift correction
                
                # icolR = np.array([[icol_,R_]]*len(Xh))
                icolR = np.array([[icol,R]]*len(Xh))
                XH_ = np.concatenate([Xh,icolR],axis=-1)
                XH.extend(XH_)
    XH = np.array(XH)
    return XH

def select_brighter_spots(XF, medh, uRs, th_h):
        ths = medh[:, 1] + th_h * medh[:, 2]
        ths_ = np.zeros(np.max(uRs) + 1)
        ths_[uRs] = ths
        H = XF[:, -5]
        Rs = XF[:, -3].astype(int)
        keeph = H > ths_[Rs]
        return XF[keeph]

def compute_chrom_abb_M(
    xf_dir=r'D:\GBM39\ecDNATracer\fulldata',
    save_f=r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennyTraces\medh_uRs.npz',
    th_h=3,
    max_dist=3,
    neighbor_cutoff=150,
    color_pair=(0, 1),
    num_neighbors=1000
):

    Xfls = glob.glob(f'{xf_dir}\\*--XF.npz')
    medh = np.load(save_f)['medh']
    uRs = np.load(save_f)['uRs']

    difs, centers, hfactors = [], [], []

    for fl in tqdm(Xfls):
        XF = np.load(fl)['XF']
        XF_ = select_brighter_spots(XF, medh, uRs, th_h=th_h)

        cor = XF_[:, -6]
        XF_ = XF_[cor > 0.5]
        X = XF_[:, :3]
        R = XF_[:, -3]
        col = XF_[:, -4]
        H = XF_[:, -5]

        tree = KDTree(X)
        res = tree.query_pairs(max_dist, output_type='ndarray')
        res = np.concatenate([res, res[:, ::-1]], axis=0)
        i0, i1 = res.T
        gen_dist = np.abs(R[i0] - R[i1])
        keep = gen_dist == 1
        i0, i1 = i0[keep], i1[keep]
        keep = (col[i0] == color_pair[0]) & (col[i1] == color_pair[1])
        i0_, i1_ = i0[keep], i1[keep]

        if len(i0_) == 0:
            continue

        dif = X[i0_] - X[i1_]
        h0 = H[i0_]
        h1 = H[i1_]
        hfactor = np.median(h1 / h0)
        center = X[i0_]
        difs.append(dif)
        centers.append(center)
        hfactors.append(hfactor)

    centers = np.concatenate(centers)
    difs = np.concatenate(difs)

    tree = KDTree(centers)
    dd, ii = tree.query(centers, num_neighbors, workers=-1)
    difs_ = difs[ii]
    difs_[dd > neighbor_cutoff] = np.nan
    difsF = np.nanmean(difs_, axis=1)

    centers1 = centers
    centers2 = centers - difsF

    M = calc_color_matrix(centers2, centers1, order=2)
    centers1T = apply_colorcor(centers1,m=M)
    return M, centers1, centers2, centers1T


def prepare_input_fov_chromabb(fov,
                         analysis_folder=r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennyAnalysis',
    save_fld_traces=r'D:\GBM39\ecDNATracer\fulldataBB',
    segm_folder = r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennySegmentation\merged_segmentation',
    pix_size = [0.25, 0.108333, 0.108333],
                              chrm_fl = r"C:\GBM39\ecDNATracer\dic_chromatic_abberation_Jenny_Scope4_07102025.pkl",
                               dic_hyb_col_fl = "C:/GBM39/design/FFBBDNA_252color-dic_hyb_color.pkl",
                              Rmin = 1, Rmax = 252, save = True, dapi_segm_only = False):
    
    os.makedirs(save_fld_traces, exist_ok=True)
    save_fl_traces = os.path.join(save_fld_traces, f"{fov}_colorflip_chromabb--XF.npz")
    
    # get all segm files
    if dapi_segm_only:
        segm_fls = glob.glob(os.path.join(segm_folder, '*--dapi_segm.npz'))
    else:
        segm_fls = glob.glob(os.path.join(segm_folder, '*--dapi-cyto_segm.npz'))
    dic_segm_fls = dict(zip([os.path.basename(fl).split('--')[0] for fl in segm_fls], segm_fls))
    segm_merged_fl = dic_segm_fls[fov]
    
    # Direct glob for fits just for this FOV
    fits_fov = glob.glob(os.path.join(analysis_folder, f'{fov}*__Xhfits.npz'))
    fits_chr = [fl for fl in fits_fov if is_chr(fl)]

    # Direct glob for drift file
    drift_match = glob.glob(os.path.join(analysis_folder, f'drift*{fov}*'))
    if not drift_match:
        raise FileNotFoundError(f"No drift file found for FOV: {fov}")
    drift_fl = drift_match[0]


    # Sort and create dictionary
    ordered_fits_chr = np.array(fits_chr)[np.argsort([get_hindex(fl) for fl in fits_chr])]
    # dic_fits_chr = {get_R(fl): fl for fl in ordered_fits_chr} 
    ## TODO: use high quality read FOV < 50
    dic_fits_chr = get_dic_fits_chr(ordered_fits_chr, None)
    Rs = np.sort(list(dic_fits_chr.keys()))


    # Load drift data
    drifts, flds, fov_, fl_ref = np.load(drift_fl, allow_pickle=True)
    dic_drifts = {os.path.basename(fld): drft[0] for fld, drft in zip(flds, drifts)}

    # Load segmentation files
    if dapi_segm_only:
        im_segm = np.load(segm_merged_fl)['segm']
        im_segmNuc = np.load(segm_merged_fl)['segm']
    else:
        im_segm = np.load(segm_merged_fl)['cyto_segm']
        im_segmNuc = np.load(segm_merged_fl)['dapi_segm']
    shape = np.load(segm_merged_fl)['shape']
    resc = np.round(shape / im_segm.shape).astype(int)
    im_segm_ = im_segm  # Optionally expand segmentation
    # Get drift and chrom abb corrected matrix
    # XH = get_XH_colorflip(dic_fits_chr, dic_drifts, th_h=0, th_cor=0,chrm_fl = None)
    XH = get_XH_colorflip_chromabb(dic_fits_chr, dic_drifts, th_h=0, th_cor=0.25, 
                                   chrm_fl=chrm_fl, Rmin = Rmin, Rmax = Rmax, dic_hyb_col_fl = dic_hyb_col_fl)

    # Assign to cells
    icells = np.zeros(len(XH))
    Xred = np.round(XH[:, :3] / resc).astype(int)
    keep = np.all((Xred < im_segm_.shape) & (Xred >= 0), axis=-1)
    icells[keep] = im_segm_[tuple(Xred[keep].T)]

    # Identify nuclear markers
    isnuc = np.zeros(len(XH))
    isnuc[keep] = im_segmNuc[tuple(Xred[keep].T)] > 0

    # Concatenate data
    XF = np.concatenate([XH[icells > 0], isnuc[icells > 0][:, np.newaxis], icells[icells > 0][:, np.newaxis]], axis=-1)

    # Save processed data
    if save:
        np.savez(save_fl_traces, XF=XF, pix_size=pix_size)
    return XF


def get_tracer_input_points_per_cell(XF, th_h, fovcell, pix_size,
                                    medh = np.load(r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennyTraces\medh_uRs.npz')['medh'], 
                                    uRs = np.load(r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennyTraces\medh_uRs.npz')['uRs']):
    ## select one cell
    XF_ = select_brighter_spots(XF,medh,uRs,th_h=th_h)
    XFC = XF_[fovcell==XF_[:,-1]]
    X = XFC[:,:3]*pix_size
    H = np.log(XFC[:,-5])
    R = XFC[:,-3]-1
    Col = XFC[:,-4]
    Xfcell = np.concatenate([X,H[:,np.newaxis],Col[:,np.newaxis],R[:,np.newaxis]],axis=-1)
    return Xfcell

##### ---------------
#### anchor points
##### ---------------
from scipy.spatial import cKDTree

def remove_close_points(XH, dth=3):
    """
    Remove points from XH that are within Euclidean distance dth of each other,
    computed only on the first three columns (z, x, y). Keeps the first in each cluster.

    Parameters:
    - XH: numpy array of shape (N, D), where D >= 3 and first three columns are coordinates
    - dth: float, minimum allowed distance between any two points

    Returns:
    - XH_filtered: numpy array of filtered points (all columns retained)
    """
    coords = XH[:, :3]
    tree = cKDTree(coords)
    N = len(coords)
    keep = np.ones(N, dtype=bool)

    for i in range(N):
        if not keep[i]:
            continue
        neighbors = tree.query_ball_point(coords[i], dth)
        for j in neighbors:
            if j > i:
                keep[j] = False

    return XH[keep]
    

def get_bright_points_per_R(XF, iR, medh, uRs,
                            th_hlow = 6, ## std above the min
                            th_dd = 3, H_col = -5):
    '''
    return XH0_bright, XH1_bright, and Xmatch_avg (average X of colocalized points)
    For bright spot selection, using a std approach
    '''
    ## brightness threshold

    ths = medh[:,1]+th_hlow*medh[:,2]
    ths_ = np.zeros(np.max(uRs)+1)
    ths_[uRs]=ths
    H = XF[:,H_col]
    Rs= XF[:,-3].astype(int)
    keeph = H>ths_[Rs]
    XF_ = XF[keeph]

    ## keep only that iR
    XH = XF_[XF_[:, -3] == iR]

    ## being more strict
    ## per color, no points within 3 pixels can be selected twice
    XH_ = remove_close_points(XH, dth = th_dd)

    
    return XH_


def get_anchor_points_per_fov(ifovcell, XF_downstream, XF_del,
                             medh, uRs, 
                              th_hlow = 10, th_dd = 5,
                             save_fld = r'D:\GBM39\ecDNATracer\gridSearch_tracesBB_chromabb\anchor_points-iR73_253_254', force = False):
    
    save_fl = os.path.join(save_fld, f'cell{int(ifovcell)}-th_h{th_hlow}-anchor_points-iR73_253_254.npz')
    if not os.path.exists(save_fl) or force:

        ## downstream
        X253 = get_bright_points_per_R(XF_downstream, iR = 253, medh = medh, uRs = uRs,
                              th_hlow = th_hlow, ## std above the min
                            th_dd = th_dd) ## distance in pixel

        X254 = get_bright_points_per_R(XF_downstream, iR = 254, medh = medh, uRs = uRs,
                              th_hlow = th_hlow, ## std above the min
                            th_dd = th_dd) ## distance in pixel

        X73 = get_bright_points_per_R(XF_del, iR = 73, medh = medh, uRs = uRs,
                              th_hlow = th_hlow, ## std above the min
                            th_dd = th_dd) ## distance in pixel

        ## save it for each cell
        np.savez(save_fl, X253 = X253, X254 = X254, X73 = X73)
        return X73, X253, X254
    else:
        X73 = np.load(save_fl)['X73']
        X253 = np.load(save_fl)['X253']
        X254 = np.load(save_fl)['X254']
        return X73, X253, X254



