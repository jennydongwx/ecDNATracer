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
    XF_ = select_britgher_spots(XF,medh,uRs,th_h=th_h)
    XFC = XF_[fovcell==XF_[:,-1]]
    X = XFC[:,:3]*pix_size
    H = np.log(XFC[:,-5])
    R = XFC[:,-3]-1
    Col = XFC[:,-4]
    Xfcell = np.concatenate([X,H[:,np.newaxis],Col[:,np.newaxis],R[:,np.newaxis]],axis=-1)
    return Xfcell


