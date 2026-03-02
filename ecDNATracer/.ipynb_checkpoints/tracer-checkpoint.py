import matplotlib.pylab as plt
import numpy as np
import os
import pandas as pd
from tqdm import tqdm 
#### ------------------------- ####
#### weight helper function
#### ------------------------- ####
def w(x,gd=1,s1=0.085,normed=False): 
    sigmasq = 0.025**2
    k = (s1*s1-2*sigmasq)/1
    ssq = 2*sigmasq+k*gd
    xsq = x*x
    w_= 4*np.pi*xsq/(2*np.pi*ssq)**(3/2)*np.exp(-xsq/2/ssq)
    if normed:
        w_ = w_/np.sum(w_)
    return w_

def logw(x,gd=1,s1=0.085): 
    sigmasq = 0.025**2
    k = (s1*s1-2*sigmasq)/1
    ssq = 2*sigmasq+k*gd
    xsq = x*x
    #w_= 4*np.pi*xsq/(2*np.pi*ssq)**(3/2)*np.exp(-xsq/2/ssq)
    logw = np.log(4*np.pi*xsq/(2*np.pi*ssq)**(3/2))-xsq/2/ssq
    return logw
    
#### ------------------------- ####
#### graph search helper function
#### ------------------------- ####

def get_best_path(layers,Q,dic_coords,pairs,W):
    import networkx as nx
    G = nx.DiGraph()
    G.add_node("start")
    G.add_node("end")

    N = len(layers)

    # Add candidate nodes and edges from dummy start.
    # (Here we assume layers are numbered 0, 1, …, N-1.)
    for i, layer in enumerate(layers):
        for j, point in enumerate(layer):
            node = (i, j)
            G.add_node(node)
            # Penalty for skipping the first i layers:
            cost = 2*(i + 1) * Q
            G.add_edge("start", node, weight=cost)
        # Add edges from candidate nodes to dummy end node.
    for i, layer in enumerate(layers):
        for j, point in enumerate(layer):
            node = (i, j)
            # Penalty for skipping the remaining layers after layer i.
            cost = 2*(N - i) * Q
            G.add_edge(node, "end", weight=cost)
    
    for (i1,i2),w in zip(pairs,W):
        i,j = dic_coords[i1]
        k,l = dic_coords[i2]
        node_from = (i, j)
        node_to = (k, l)
        penalty = 2*(k - i - 1) * Q
        cost = w + penalty
        node_from = (i, j)
        node_to = (k, l)
        G.add_edge(node_from, node_to, weight=cost)
    path = nx.shortest_path(G, source="start", target="end", weight="weight")
    path=path[1:-1]
    return path

def plot_trace(Xtrace,Xf):
    trace_ids = Xtrace[:,-2]
    trace_ids = trace_ids[trace_ids>=0]
    vals,cts = np.unique(trace_ids,return_counts=True)
    ibest = vals[np.argmax(cts)]
    #plt.figure()
    plt.plot(Xtrace[:,0],Xtrace[:,1],'o')
    #plt.plot(X[ibest,:,0],X[ibest,:,1],'.-')
    plt.plot(Xf[Xf[:,-2]==ibest,0],Xf[Xf[:,-2]==ibest,1],'k.')
    #plt.show()


from scipy.spatial import KDTree
class Tracer():
    def __init__(self):
        pass
    def simulate_traces(self,NC=30,NR=252,pmin=0.3,pmax=0.7,lam_noise=10,rnuc = 5,plt_val=True,
                    hm_F = 10000,
                    hm_T = 20000,
                    sigma_T = 10000,
                    sigma_F = 20000,hmin=5000):
        self.NC= NC
        self.NR=NR
        self.pmin = pmin
        self.pmax = pmax
        self.lam_noise = lam_noise
        self.rnuc=rnuc
        self.plt_val=plt_val
        self.hm_F,self.hm_T,self.sigma_F,self.sigma_T,self.hmin=hm_F,hm_T,sigma_F,sigma_T,hmin
        self.X,self.ps,self.Xf= simulate_traces(NC=NC,NR=NR,pmin=pmin,pmax=pmax,
                                                lam_noise=lam_noise,rnuc = rnuc,plt_val=plt_val,
                                                hm_F = hm_F,
                                                hm_T = hm_T,
                                                sigma_T = sigma_T,
                                                sigma_F = sigma_F,hmin=hmin)
        #### Jenny patching on refine
        self.X_refined_traces = None
    
    def get_layers(self,D=0.6,dx=0.05,NbinsH=50,is_circ = True,use_H=True, iR = None, chrm_fl = None):
        self.D = D
        self.dx=dx
        self.NbinsH = NbinsH
        self.is_circular = is_circ
        self.use_H = use_H
        
        
        Xf = self.Xf.copy()
        
        if is_circ:
            Rs = Xf[:,-1]
            MR = np.max(Rs)+1
            Xf = np.concatenate([Xf,Xf+[0,0,0,0,0,MR]])
            
        X = Xf[:,:3]
        tree = KDTree(X)
        R = Xf[:,-1].astype(int)
        pairs = tree.query_pairs(D,output_type='ndarray')
        R1,R2 = R[pairs].T
        pairs = pairs[R1!=R2]
        pairs = np.array([p[ip]for ip,p in zip(np.argsort(R[pairs],axis=-1),pairs)])
        R1,R2 = R[pairs].T
        gd = np.abs(R1-R2).astype(float)
        ### TODO
        # Add 4.4 if iR is defined and either R1 or R2 equals iR
        # this is a fix for 27kb exon III del
        if iR is not None:
            mask = (R1 <= iR) & (R2 >= iR + 1)
            gd[mask] += 4.4
            if is_circ:
                # ...and also the same boundary in the duplicated period
                mask_dupe = (R1 <= iR + MR) & (R2 >= iR + MR + 1)
                gd[mask_dupe] += 4.4
            
            
        x = np.linalg.norm(X[pairs[:,0]]-X[pairs[:,1]],axis=-1)
        W = -(logw(x+dx,gd=gd)+np.log(dx))

        Rs = Xf[:,-1]
        MR = np.max(Rs)+1
        layers = [Xf[Rs==R]for R in np.arange(MR)]
        indX = np.arange(len(Xf))
        layers_inds = [indX[Rs==R]for R in np.arange(MR)]
        dic_coords={}
        for i, layer in enumerate(layers_inds):
                for j, point in enumerate(layer):
                    dic_coords[(i,j)]=point
                    dic_coords[point]=(i,j)

        Q = -(logw(D+dx,gd=1)+np.log(dx))
        
        logH=None
        if use_H:
            ## TODO: convert to normalized brightness here
            H = Xf[:,3]
            if chrm_fl is not None:
                dic_chrom = pickle.load(open(chrom_fl, 'rb'))

                # Build a mapping from color to hfactor
                color_to_hfactor = {
                    int(k.replace('hfactor', '')): v for k, v in dic_chrom.items() if k.startswith('hfactor')
                }

                # Get color per row (assumes int like 0,1,2)
                col_vec = XfT[:, -2].astype(int)

                # Create a vector of hfactor per row
                hfactor_vec = np.array([color_to_hfactor.get(c, 1) for c in col_vec])

                # Apply element-wise multiplication to H (column index 3)
                H = np.e**XfT[:, 3]
                H = np.log(H * hfactor_vec)
            
            
            hcts,hvals = np.histogram(H,bins=NbinsH)
            pXh = np.log(np.cumsum(hcts)/np.sum(hcts))
            logH = -pXh[np.clip(np.sum(H[:,np.newaxis]>hvals,axis=-1),0,pXh.shape[0]-1)]
            W = W+np.sum(logH[pairs],axis=-1)
            Q=Q+np.max(logH)
        
        self.Xf_copy = Xf.copy()
        self.Q = Q
        self.W = W
        self.logH = logH
        self.pairs = pairs
        self.dic_coords = dic_coords
        self.layers=layers

    def get_traces(self,fr_th = 0.25,plt_val=True, verbose = False):
        pairs=self.pairs
        layers = self.layers
        Xf = self.Xf_copy
        dic_coords = self.dic_coords
        W = self.W
        Q=self.Q
        Xtraces=[]
        remove=[]
        Rs = Xf[:,-1]
        MR = np.max(Rs)+1
        while True:
            keep_pairs = ~np.any(np.in1d(pairs,remove).reshape(pairs.shape),axis=-1)
            path=get_best_path(layers,Q,dic_coords,pairs[keep_pairs],W[keep_pairs]);
            Xtrace = np.array([Xf[dic_coords[p]] for p in path])
            fr = len(Xtrace)/MR
            if fr<fr_th:
                break
            if verbose:
                print(len(Xtraces)+1,len(Xtrace))
            if plt_val:
                plot_trace(Xtrace,Xf)
                plt.show()
            Xtraces.append(Xtrace)
            remove += [dic_coords[p] for p in path]
            self.remove=remove
            self.traces = Xtraces

    def prune_traces(self, fr_th_prune = 0.5):
        '''
        only use on circular traces
        get only the first half, and only keep traces that pass threshold
        fr_th_prune: percentage of trace in R252 rounds
        '''
        Xtracesf = traces_to_Xtraces(self.traces)
        self.Xtraces = Xtracesf
        if not self.is_circular:
            self.X_pruned_traces = Xtracesf
        else:
            MR=np.max(self.Xf[:,-1])
            pruned_traces = []
            for Xtrace in self.traces:
                iRs = Xtrace[:, -1]
                keep_trace = (iRs <= MR)
                if sum(keep_trace) > fr_th_prune * MR:
                    pruned_traces.append(Xtrace[keep_trace])
            self.X_pruned_traces = traces_to_Xtraces(pruned_traces)
            self.fr_th_prune = fr_th_prune

#### ------------------------- ####
#### Helper functions: trace formatting
#### ------------------------- ####   
def traces_to_Xtraces(traces):
    """
    Converts a list of (N_i x 6) arrays into a single (N_total x 7) array.
    The 7th column stores the index in the original list.
    """
    Xtraces = np.vstack([
        np.hstack([arr, np.full((arr.shape[0], 1), i)])  # Add index column
        for i, arr in enumerate(traces)
    ])
    return Xtraces


def flatten_trace(XTraces_multi):
    XTraces_flat = []
    trace_id_counter = 0

    for block in XTraces_multi:
        trace_ids = np.unique(block[:, -1])
        id_map = {old_id: trace_id_counter + i for i, old_id in enumerate(trace_ids)}

        for old_id in trace_ids:
            mask = block[:, -1] == old_id
            trace = block[mask].copy()
            trace[:, -1] = id_map[old_id]  # Replace with unique trace ID
            XTraces_flat.append(trace)

        trace_id_counter += len(trace_ids)
    return XTraces_flat


#### ------------------------- ####
#### Breakdown rough traces
#### ------------------------- ####                
### updated union find
class UnionFindWithMembers:
    def __init__(self, n):
        self.parent = np.arange(n)
        self.members = {i: [i] for i in range(n)}  # track members of each root

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        xr = self.find(x)
        yr = self.find(y)
        if xr == yr:
            return

        # Always attach smaller group to larger one
        if len(self.members[xr]) < len(self.members[yr]):
            xr, yr = yr, xr

        # Merge yr into xr
        self.parent[yr] = xr
        self.members[xr].extend(self.members[yr])
        del self.members[yr]

    def groups(self):
        traces = {}
        for root, nodes in self.members.items():
            for node in nodes:
                traces[node] = root
        return traces
    
def break_down_rough_traces(XfT, dth = 0.75, iR = None, is_circ = True):
    from scipy.spatial import KDTree
    from tqdm import tqdm
    tree = KDTree(XfT[:,:3])
    pairs = tree.query_pairs(dth,output_type='ndarray')
    R = XfT[:,-1]
    GD = np.abs(np.diff(R[pairs],axis=-1)[:,0])

    # Ensure R1 < R2
    ordered_pairs = np.array([p[ip] for ip, p in zip(np.argsort(R[pairs], axis=-1), pairs)])
    R1, R2 = R[ordered_pairs].T

    # Base gap
    GD = np.abs(R1 - R2).astype(float)

    # Adjust if crossing iR
    if iR is not None:
        mask = (R1 <= iR) & (R2 >= iR + 1)
        GD[mask] += 4.4    
    if is_circ:
        GD = np.min([GD,252-GD],axis=0)

    X = XfT[:, :3]
    d = np.linalg.norm(X[pairs[:, 0]] - X[pairs[:, 1]], axis=-1)
    Ws = w(d, GD)

    # Step 3: Sort edges by descending weight
    order = np.argsort(Ws)[::-1]
    pairs_sorted = pairs[order]
    
    uf = UnionFindWithMembers(len(XfT))

    for iX1, iX2 in tqdm(pairs_sorted):
        root1 = uf.find(iX1)
        root2 = uf.find(iX2)
        if root1 == root2:
            continue
        # Get true cluster members efficiently
        members = uf.members[root1] + uf.members[root2]
        iRs_, cts_ = np.unique([R[i] for i in members], return_counts=True)
        if np.percentile(cts_, 50) == 1:
            uf.union(iX1, iX2)

    traces_uf = uf.groups()

    ## convert to cluster label instead of root node
    from collections import defaultdict

    # Group nodes by root
    cluster_map = defaultdict(list)
    for node, root in traces_uf.items():
        cluster_map[root].append(node)

    # Assign new cluster IDs
    traces_uf_labeled = {}
    for new_id, nodes in enumerate(cluster_map.values(), start=1):
        for node in nodes:
            traces_uf_labeled[node] = new_id
    return traces_uf_labeled


#### ------------------------- ####
#### Run tracer
#### ------------------------- ####

def refine_multi_trace_fixed(XFC, XT, N = 5,D=0.75, th_hlow = 1, th_fr = 0.25,
                        medh = np.load(r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennyTraces\medh_uRs.npz')['medh'], 
                        uRs = np.load(r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennyTraces\medh_uRs.npz')['uRs'],
                      iR = None,
                      is_circ = True): ### give a trace as input
    '''
    Given a tracer and a select trace XT, refine the trace with neighbor spots
    
    XFC: extract from self.Xf, all points for that cell
    XT: matrix for a single trace
    N: number of candidates to keep for each R
    th_h: std of brightness (not log) threshold for neighbors
    '''
    tree = KDTree(XFC[:,:3]) 
    ### search for all the points within distance 0.5 um
    neighX = XT[:,:3]
    ## caveat: this might result in picking points from a different trace
    res = tree.query_ball_point(neighX,D)
    neighs = np.unique([r for rs in res for r in rs])
    neighR = XFC[neighs][:,-1]
    neighH = XFC[neighs][:,-3]

    ##top N spots per R
    all_inds = []
    for R in np.unique(neighR):
        m = (neighR == R)
        if np.any(m):
            isort = np.argsort(neighH[m])[::-1][:N]
            all_inds.extend(neighs[m][isort])
    # for R in uRs:
    #     keep = R==neighR
    #     isort = np.argsort(neighH[keep])[::-1][:N] 
    #     all_inds.extend(neighs[keep][isort])
    XFC = XFC[all_inds]

    ## select brighter spots with lower th_h
    ths = medh[:,1]+th_hlow*medh[:,2]
    ths_ = np.zeros(np.max(uRs)+1)
    ths_[uRs]=ths
    H = np.e**XFC[:,-3]
    Rs= XFC[:,-1].astype(int) + 1
    keeph = H>ths_[Rs]
    XFC_ = XFC[keeph]
    if XFC_.size == 0:
        return None

    ## start new tracer for just this trace
    tracer = Tracer()
    tracer.Xf=XFC_
    tracer.get_layers(D=D, dx=0.1, NbinsH=50, is_circ=is_circ, use_H=True, iR = iR)
    
    ## get all possible trace from this
    tracer.get_traces(fr_th=th_fr,plt_val=False) ### stops at 25% completion of the trace.
    if hasattr(tracer, "traces"): ## this is the case where first trace already < 25%
        tracer.prune_traces(fr_th_prune= th_fr) ## this cuts the trace to only 1-252
        return tracer.X_pruned_traces
    else:
        return None
    
#### ------------------------- ####
#### Remove duplicates #######
#### ------------------------- ####  

def format_distance_martix_single(Xtr, cell_id, nregs = 252, compute_mat = True):
    '''
    Given Xtr: list of N traces

    Return:
    - traces : N x 252 x 6 ## z_um,x_um,y_um, logH,col, cell_id
    - mat: N x 252 x 252 ## pairwise distance between loci
    '''
    dic_header = {'z_um': 0, 'x_um': 1, 'y_um': 2, 'logH': 3, 'col': 4, 'R': 5, 'trace_id': 6}

    Xtr = np.concatenate(Xtr)
    # cell_id = float(os.path.basename(fl).split('-th')[0].replace('cell',''))
    Xtr = np.concatenate([Xtr,[[cell_id]]*len(Xtr)],axis=-1)
    trace_id = Xtr[:,dic_header['trace_id']].astype(np.uint64)
    H_id = Xtr[:, dic_header['R']].astype(np.int64)
    ntraces = int(np.max(trace_id))+1
    traces = np.zeros([ntraces,nregs,6])+np.nan
    traces[trace_id,H_id]=Xtr[:,[0,1,2,3,4, -1]] ## z_um,x_um,y_um, logH,col, cell_id

    if compute_mat:
        from scipy.spatial.distance import pdist,squareform
        mats = [squareform(pdist(tr))for tr in traces[:,:,:3]]
        return traces, mats
    return traces, None

def gather_distance_matrix(trace_fls, tr_type = 'Xtraces', nregs = 252,compute_mat=True):
    '''
    traces_all: N_traces x 252 x 6 ## z_um,x_um,y_um, logH,col, cell_id
    
    mats_all: N_traces x 252 x 252
    '''
    mats_all = []
    traces_all = []
    for fl in tqdm(trace_fls):
        Xtr =np.load(fl, allow_pickle = True)[tr_type]
        if len(Xtr) == 0:
            continue
        cell_id = float(os.path.basename(fl).split('-th')[0].replace('cell',''))
        traces, mats =  format_distance_martix_single(Xtr, cell_id = cell_id, nregs = nregs, compute_mat = compute_mat)
        traces_all.extend(traces) 
        if compute_mat:
            mats_all+=mats
    traces_all = np.array(traces_all)
    mats_all = np.array(mats_all)
    return traces_all, mats_all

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
    
#### ------------------------- ####
#### Tracer wrapper
#### ------------------------- #### 
dic_header = {'z_um': 0, 'x_um': 1, 'y_um': 2, 'logH': 3, 'col': 4, 'R': 5, 'trace_id': 6}
def trace_cell_preEM_fixed(
    fovcell,
    input_fld=r'D:\GBM39\ecDNATracer\tracer_input_pointsBB_chromabb',
    result_fld=r'D:\GBM39\ecDNATracer\gridSearch_tracesBB_chromabb\linear_th_h2.0-D0.75-HTrue-traces',
    medh_uRs_npz_path=r'C:\GBM39\TK_FFBBL1_SampleA_1_27_2023__JennyTraces\medh_uRs_chromabb.npz',
    dic_header=dic_header,
    dth=0.75,
    th_hlow=2,
    th_fr=0.25,
    Gth=12,
    NbinsH=50,
    dx=0.05,
    th_overlap=0.1,
    min_trace_len_frac=0.25,
    NR = 252,
    iR=72, ### should be 0 indexed here
    N_neigh = 100,
    is_circ=False,
    force=False
):
    """
    Main trace processing pipeline for a single cell.

    If the result already exists at save_fl and force is False, load and return it.

    Returns:
    - XTraces_flat, Xtraces_EM, Xtraces_EM_converge, traces_cell_linear_keep
    """
    os.makedirs(result_fld, exist_ok=True)
    save_fl = os.path.join(result_fld, f'cell{fovcell}-th_h{th_hlow}-D{dth}-Hpos-traces.npz')

    # Return early if result already exists
    if os.path.exists(save_fl) and not force:
        data = np.load(save_fl, allow_pickle=True)
        return data['Xtraces']
    
    # Load XfT input
    XfT = np.load(os.path.join(input_fld, f'cell{fovcell}--th_h{th_hlow}--XfT.npy'))

    # Break down rough trace neighborhood
    trace_uf_linear = break_down_rough_traces(XfT, dth=dth, iR=iR, is_circ=is_circ)
    pointID = np.array(list(trace_uf_linear.keys()))
    traceID = np.array(list(trace_uf_linear.values()))

    # Refinement
    # for each trace neighborhood, search
    XTraces_multi_linear = []
    npz_data = np.load(medh_uRs_npz_path)
    medh, uRs = npz_data['medh'], npz_data['uRs']

    for trid in tqdm(np.unique(traceID)):
        XTrace = XfT[pointID[traceID == trid]]
        if len(XTrace) > NR * min_trace_len_frac:
            XTraceRef = refine_multi_trace_fixed(
                XfT, XTrace, N=N_neigh, D=dth, th_hlow=th_hlow, th_fr=th_fr,
                medh=medh, uRs=uRs, iR=iR, is_circ=is_circ
            )
            if XTraceRef is not None:
                XTraces_multi_linear.append(XTraceRef)

    XTraces_flat = flatten_trace(XTraces_multi_linear)
    np.savez(save_fl,
             Xtraces=np.array(XTraces_flat, dtype=object))
    return XTraces_flat



## run it with try and catch
def trace_per_cell_with_trycatch(fovcell,
                                 input_fld=r'D:\GBM39\ecDNATracer\tracer_input_points___invitro_03012025',
                                result_fld=r'D:\GBM39\ecDNATracer\gridSearch_tracesBB_chromabb\linear_th_h2.0-D0.75-HTrue-traces',
                                is_circ = False,
                                medh_uRs_npz_path=r'C:\GBM39\invirto_030125\medh_uRs_chromabb.npz',
                                NR = 252, th_hlow = 2.0, dth = 0.75, th_overlap = 0.0001):
    try:
        ## run tracer
        XTraces_flat = trace_cell_preEM_fixed(
            fovcell = fovcell, 
            input_fld = input_fld, result_fld = result_fld,  medh_uRs_npz_path = medh_uRs_npz_path,
            is_circ = is_circ, NR = NR, th_hlow = th_hlow)
        print(f'cell {fovcell}: {len(XTraces_flat)} traces')
        
        ## cleanup
        trace_fl = rf'{result_fld}\cell{fovcell}-th_h{th_hlow}-D{dth}-Hpos-traces.npz'
        with np.load(trace_fl, allow_pickle=True) as data:
            traces_tracerO, _ = gather_distance_matrix([trace_fl], tr_type = 'Xtraces',compute_mat=False)
            if len(traces_tracerO) == 1:
                traces_tracerOF = traces_tracerO
            elif len(traces_tracerO) == 0:
                return (fovcell, 'No clean up needed')
            else:
                traces_tracerOF = filter_overlapping_traces_per_cell(traces_tracerO, th_overlap=th_overlap, min_cell_size=10**6)
            # Repack data into dict and add new key
            data_dict = dict(data)
            data_dict['Xtraces_manual_clean'] = traces_tracerOF
            np.savez(trace_fl, **data_dict)            

        return (fovcell, "success")

    except Exception as e:
        import traceback
        return (fovcell, f"error: {str(e)}\n{traceback.format_exc()}")
