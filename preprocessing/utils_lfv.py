import numpy as np
import awkward as ak
from numba import njit
from numba.typed import List
from numba import types
import matplotlib.pyplot as plt
import mplhep as hep
import pandas as pd
import argparse

@njit
def mu_tauh_preprocessing(dataset):

    indices = []
    mask_muons = []
    mask_taus = []
    mask_tauprods = []

    for num, event in enumerate(dataset):

        n_mu = len(event.Muon)
        n_tau = len(event.Tau)
        n_tauprod = len(event.TauProd)

        # Reject if no objects
        if n_mu == 0 or n_tau == 0:
            continue

        # Masks for this event
        mu_mask = np.zeros(n_mu, dtype=np.bool_)
        tau_mask = np.zeros(n_tau, dtype=np.bool_)

        # Pair-based selection
        for i in range(n_mu):
            mu = event.Muon[i]

            # Muon selection
            if mu.genPartFlav != 1: #prompt muon
                continue
            if mu.pt < 26:
                continue
            if abs(mu.eta) > 2.1:
                continue

            for j in range(n_tau):
                tau = event.Tau[j]

                # Tau selection
                if tau.genPartFlav != 5: #true hadronic tau
                    continue
                if tau.genPartIdx not in [0,1]: 
                    continue
                if tau.decayMode in [5,6]:
                    continue
                if tau.pt < 30:
                    continue
                if abs(tau.eta) > 2.3:
                    continue

                # Opposite charge requirement
                if mu.charge == tau.charge:
                    continue

                # Valid pair → mark both
                mu_mask[i] = True
                tau_mask[j] = True

        # Count selected objects
        count_mu = 0
        count_tau = 0
        selected_mu_idx = -1
        selected_tau_idx = -1

        for i in range(n_mu):
            if mu_mask[i]:
                count_mu += 1
                selected_mu_idx = i

        for j in range(n_tau):
            if tau_mask[j]:
                count_tau += 1
                selected_tau_idx = j

        # Require exactly one muon and one tau
        if count_mu != 1 or count_tau != 1:
            continue

        # Tau products mask: associate  tau decay products to selected tau
        tauprod_mask = np.zeros(n_tauprod, dtype=np.bool_)
        for k in range(n_tauprod):
            if event.TauProd[k].tauIdx == selected_tau_idx: 
                tauprod_mask[k] = True

        # Accepted events
        indices.append(num)
        mask_muons.append(mu_mask)
        mask_taus.append(tau_mask)
        mask_tauprods.append(tauprod_mask)

    return indices, mask_muons, mask_taus, mask_tauprods


@njit
def ele_tauh_preprocessing(dataset):

    indices = []
    mask_electrons = []
    mask_taus = []
    mask_tauprods = []

    for num, event in enumerate(dataset):

        n_ele = len(event.Electron)
        n_tau = len(event.Tau)
        n_tauprod = len(event.TauProd)

        # Reject if no objects
        if n_ele == 0 or n_tau == 0:
            continue

        # Masks for this event
        ele_mask = np.zeros(n_ele, dtype=np.bool_)
        tau_mask = np.zeros(n_tau, dtype=np.bool_)

        # Pair-based selection
        for i in range(n_ele):
            el = event.Electron[i]

            # Electron selection
            if el.genPartFlav != 1: #prompt electron
                continue
            if el.pt < 27:
                continue
            if abs(el.eta) > 2.1:
                continue

            for j in range(n_tau):
                tau = event.Tau[j]

                # Tau selection
                if tau.genPartFlav != 5: #true hadronic tau
                    continue
                if tau.genPartIdx not in [0,1]: 
                    continue
                if tau.decayMode in [5,6]:
                    continue
                if tau.pt < 30:
                    continue
                if abs(tau.eta) > 2.3:
                    continue

                # Opposite charge requirement
                if el.charge == tau.charge:
                    continue

                # Valid pair → mark both
                ele_mask[i] = True
                tau_mask[j] = True

        # Count selected objects
        count_ele = 0
        count_tau = 0
        selected_ele_idx = -1
        selected_tau_idx = -1

        for i in range(n_ele):
            if ele_mask[i]:
                count_ele += 1
                selected_ele_idx = i

        for j in range(n_tau):
            if tau_mask[j]:
                count_tau += 1
                selected_tau_idx = j

        # Require exactly one electron and one tau
        if count_ele != 1 or count_tau != 1:
            continue

        # Tau products mask: associate  tau decay products to selected tau
        tauprod_mask = np.zeros(n_tauprod, dtype=np.bool_)
        for k in range(n_tauprod):
            if event.TauProd[k].tauIdx == selected_tau_idx:
                tauprod_mask[k] = True

        # Event accepted
        indices.append(num)
        mask_electrons.append(ele_mask)
        mask_taus.append(tau_mask)
        mask_tauprods.append(tauprod_mask)

    return indices, mask_electrons, mask_taus, mask_tauprods


@njit
def store_gen_plus_jets(dataset, pairType):

    indices = []
    gen_objects = []
    selected_jets = []

    for num, event in enumerate(dataset):

        # ------------------------------------------------------------
        # Tau: Reco tau ─► matched GenVisTau ─► parent GenPart tau
        # ------------------------------------------------------------

        if len(event.Tau) == 0:
            continue

        tau = event.Tau[0]

        # tau must have valid genPartIdx
        if tau.genPartIdx < 0 or tau.genPartIdx >= len(event.GenVisTau):
            continue

        vis = event.GenVisTau[tau.genPartIdx]
        mother_idx = vis.genPartIdxMother

        if mother_idx < 0 or mother_idx >= len(event.GenPart):
            continue

        pdg_mother = event.GenPart[mother_idx].pdgId
        if abs(pdg_mother) != 15:
            continue

        gp_tau = event.GenPart[mother_idx]

        # --------------------------------------------
        # Lepton: Reco μ/e ─► matched GenPart μ/e
        # --------------------------------------------

        if pairType == "mu_tauh":
            if len(event.Muon) == 0:
                continue
            lep = event.Muon[0]
            pdg_target = 13

        elif pairType == "ele_tauh":
            if len(event.Electron) == 0:
                continue
            lep = event.Electron[0]
            pdg_target = 11

        else:
            continue

        # lepton must have valid genPartIdx
        if lep.genPartIdx < 0 or lep.genPartIdx >= len(event.GenPart):
            continue

        pdg_lep = event.GenPart[lep.genPartIdx].pdgId
        if abs(pdg_lep) != pdg_target:
            continue

        gp_lep = event.GenPart[lep.genPartIdx]

        # ------------------------------------------
        # Store gen tau and lepton for training
        # ------------------------------------------
        gen_objects.append([
            [gp_tau.pt, gp_tau.eta, gp_tau.phi, gp_tau.mass],
            [gp_lep.pt, gp_lep.eta, gp_lep.phi, gp_lep.mass]
        ])
        indices.append(num)

        # -------------------------
        # Isolated jet selection
        # -------------------------
        jet_mask = np.zeros(len(event.Jet), dtype=np.bool_)

        for j, jet in enumerate(event.Jet):
            djt = delta_r(jet.eta, jet.phi, tau.eta, tau.phi)
            djl = delta_r(jet.eta, jet.phi, lep.eta, lep.phi)
            jet_mask[j] = (djt > 0.4) and (djl > 0.4)

        selected_jets.append(jet_mask)

    return indices, gen_objects, selected_jets


def compute_new_features(dataset, selected_jets, pairType):

    # Sort tau decay products by transverse momentum
    dataset["TauProd"]= dataset["TauProd"][ak.argsort(dataset["TauProd"]["pt"], ascending=False)] # Sort tauprod with respect to pt for the future truncation
    
    # Compute and stores the logarithm of pT for TauProd and Tau
    dataset["Tau"] = ak.with_field(dataset["Tau"], np.log(dataset["Tau"]["pt"]), "logpt")
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], np.log(dataset["TauProd"]["pt"]), "logpt")
    
    # Perform one-hot encoding for particle type (pdgId) in TauProd (electron, muon, photon, pion, kaon)
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], ak.Array([[1 if val == 11 else 0 for val in sublist] for sublist in abs(dataset["TauProd"]["pdgId"]).tolist()]), "is_ele")
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], ak.Array([[1 if val == 13 else 0 for val in sublist] for sublist in abs(dataset["TauProd"]["pdgId"]).tolist()]), "is_mu")
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], ak.Array([[1 if val == 22 else 0 for val in sublist] for sublist in abs(dataset["TauProd"]["pdgId"]).tolist()]), "is_pho")
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], ak.Array([[1 if val == 211 else 0 for val in sublist] for sublist in abs(dataset["TauProd"]["pdgId"]).tolist()]), "is_pi")
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], ak.Array([[1 if val == 130 else 0 for val in sublist] for sublist in abs(dataset["TauProd"]["pdgId"]).tolist()]), "is_k")
    
    # Applies one-hot encoding to the decayMode feature in Tau: [0, 1, 2, 10, 11]
    dataset["Tau"] = ak.with_field(dataset["Tau"], ak.Array([[1 if val == 0 else 0 for val in sublist] for sublist in dataset["Tau"]["decayMode"].tolist()]), "dM_0")
    dataset["Tau"] = ak.with_field(dataset["Tau"], ak.Array([[1 if val == 1 else 0 for val in sublist] for sublist in dataset["Tau"]["decayMode"].tolist()]), "dM_1")
    dataset["Tau"] = ak.with_field(dataset["Tau"], ak.Array([[1 if val == 2 else 0 for val in sublist] for sublist in dataset["Tau"]["decayMode"].tolist()]), "dM_2")
    dataset["Tau"] = ak.with_field(dataset["Tau"], ak.Array([[1 if val == 10 else 0 for val in sublist] for sublist in dataset["Tau"]["decayMode"].tolist()]), "dM_10")
    dataset["Tau"] = ak.with_field(dataset["Tau"], ak.Array([[1 if val == 11 else 0 for val in sublist] for sublist in dataset["Tau"]["decayMode"].tolist()]), "dM_11")
    
    # Adjust tau product indexing (tauIdx_new) for non tau-tau events
    # tauIdx_new will be filled of zeros because there is only one tau in the tau collection, so all the tauproducts will refer to the first tau
    assert all(len(np.unique(i)) == 1 for i in dataset.TauProd.tauIdx), "Expected Tauprod information related to only one tau for ele_tauh, mu_tauh pairtype" 
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], ak.Array([[0] * len(sublist) for sublist in dataset.TauProd["tauIdx"]]), "tauIdx_new")
    dataset["TauProd"] = ak.with_field(dataset["TauProd"], ak.Array(dataset.TauProd.pt[i]/dataset.Tau.pt[i] for i in range(0, len(dataset))), "pt_ratio")   
    if pairType == 'ele_tauh':
        dataset['Electron'] = ak.with_field(dataset["Electron"], np.log(dataset["Electron"]["pt"]), "logpt")
    elif pairType == 'mu_tauh':
        dataset['Muon'] = ak.with_field(dataset["Muon"], np.log(dataset["Muon"]["pt"]), "logpt")
    
    # Select the first 3 highest pT jets per event after filtering based on selected_jets
    dataset["Jet"] = dataset["Jet"][selected_jets]
    dataset["Jet"] = dataset["Jet"][ak.argsort(dataset["Jet"]["pt"], ascending=False)]
    dataset["Jet"] = dataset["Jet"][:, :3] 

    # Compute and store the logarithm of pT for jets
    dataset["Jet"] = ak.with_field(dataset["Jet"], np.log(dataset["Jet"]["pt"]), "logpt")
    assert list(ak.num(dataset["Jet"]["pt"])).count(4) == 0

    # Compute the logarithm of MET (PFMET_logpt or MET_logpt) depending on the dataset
    if "PFMET_pt" in dataset.fields:
        dataset["PFMET_logpt"] = ak.Array(np.log(dataset.PFMET_pt))
    else:
        dataset["MET_logpt"] = ak.Array(np.log(dataset.MET_pt))
        
    return dataset


def compute_invariant_masses(dataset, gen_taus, pairType):

    # Flatten each sublist to pass the 8 values to the invariant mass function
    flattened_sublists = [sum(sublist, []) for sublist in gen_taus] 
    result = [[sublist[0], sublist[1], sublist[2], sublist[3], sublist[4], sublist[5], sublist[6], sublist[7]] for sublist in flattened_sublists]
    
    # Compute the true MC invariant mass
    inv_mass_tar = [invariant_mass(*particle_properties) for particle_properties in result]

    # Assign tag 1 to tau
    pt1 = np.array(dataset.Tau.pt[:, 0])
    eta1 = np.array(dataset.Tau.eta[:, 0])
    phi1 = np.array(dataset.Tau.phi[:, 0])
    mass1 = np.array(dataset.Tau.mass[:, 0])
    
    # Assign tag 2 to lepton (muon or electron)
    if pairType == "ele_tauh":
        pt2 = np.array(dataset.Electron.pt[:, 0])
        eta2 = np.array(dataset.Electron.eta[:, 0])
        phi2 = np.array(dataset.Electron.phi[:, 0])
        mass2 = np.array(dataset.Electron.mass[:, 0])
    elif pairType == "mu_tauh":
        pt2 = np.array(dataset.Muon.pt[:, 0])
        eta2 = np.array(dataset.Muon.eta[:, 0])
        phi2 = np.array(dataset.Muon.phi[:, 0])
        mass2 = np.array(dataset.Muon.mass[:, 0])

    # Compute the reconstructed invariant mass
    inv_mass_reco = invariant_mass(pt1, eta1, phi1, mass1, pt2, eta2, phi2, mass2)

    return inv_mass_reco, np.array(inv_mass_tar)


def mass_plot(inv_mass_reco, inv_mass_tar, out_name):
    # Generate and save a histogram comparing the invariant mass distributions of reco and true
    plt.figure(figsize=(6, 4))
    plt.style.use(hep.style.CMS)

    r_max = 150
    plt.hist(inv_mass_tar, bins=200, range=(0, r_max), histtype='step', linewidth=2, label=r'$m_{\tau\tau}^{MC}$ - $\mu = $' + str(np.round(np.mean(inv_mass_tar), 3)) + ' - ' + '$\sigma =$' + str(np.round(np.std(inv_mass_tar), 3)))
    plt.hist(inv_mass_reco, bins=200, range=(0, r_max), histtype='step', linewidth=2, color = "orange", label=r'$m_{\tau\tau}^{RECO}$ - $\mu = $' + str(np.round(np.mean(inv_mass_reco), 3)) + ' - ' + '$\sigma =$' + str(np.round(np.std(inv_mass_reco), 3)))
    plt.xlim(0, r_max)
    plt.xlabel('Invariant Mass', fontsize = 12)
    plt.ylabel('Events', fontsize = 12)
    plt.title('MC & Reco Invariant Mass Distributions', fontsize = 16)
    plt.xticks(fontsize=10)
    plt.yticks(fontsize=10)
    plt.legend(loc='upper left', fontsize=10)
    plt.savefig(out_name)
   

def invariant_mass(pt1, eta1, phi1, mass1, pt2, eta2, phi2, mass2):
    #Function to compute the invariant mass
    
    px1 = pt1 * np.cos(phi1)
    py1 = pt1 * np.sin(phi1)
    pz1 = pt1 * np.sinh(eta1)
    E1 = np.sqrt(px1**2 + py1**2 + pz1**2 + mass1**2)
    
    px2 = pt2 * np.cos(phi2)
    py2 = pt2 * np.sin(phi2)
    pz2 = pt2 * np.sinh(eta2)
    E2 = np.sqrt(px2**2 + py2**2 + pz2**2 + mass2**2)
    
    return np.sqrt((E1 + E2)**2 - (px1 + px2)**2 - (py1 + py2)**2 - (pz1 + pz2)**2)


def _pad(a, maxlen, value=0, dtype='float32'):
    """Function to pad matrices"""
    if isinstance(a, np.ndarray) and a.ndim >= 2 and a.shape[1] == maxlen:
        return a
    elif isinstance(a, ak.Array):
        if a.ndim == 1:
            a = ak.unflatten(a, 1)
        a = ak.fill_none(ak.pad_none(a, maxlen, clip=True), value)
        return ak.values_astype(a, dtype)
    else:
        x = (np.ones((len(a), maxlen)) * value).astype(dtype)
        for idx, s in enumerate(a):
            if not len(s):
                continue
            trunc = s[:maxlen].astype(dtype)
            x[idx, :len(trunc)] = trunc
        return x
    

@njit
def delta_r(eta1, phi1, eta2, phi2):
    #Function to compute the dR
    dphi = np.abs(phi1 - phi2)
    if dphi > np.pi:
        dphi = 2 * np.pi - dphi
    deta = eta1 - eta2
    
    return np.sqrt(deta**2 + dphi**2)

def delta_r_numpy(eta1, phi1, eta2, phi2):
    dphi = phi1 - phi2
    dphi = np.mod(dphi + np.pi, 2 * np.pi) - np.pi  # corretta gestione del range [-pi, pi]
    deta = eta1 - eta2
    return np.sqrt(deta**2 + dphi**2)

def compute_delta_r(taus_array):
    # Asumiendo: taus_array shape = (num_events, 2, num_features)
    eta1 = taus_array[:, 0, 1]
    phi1 = taus_array[:, 0, 2]
    eta2 = taus_array[:, 1, 1]
    phi2 = taus_array[:, 1, 2]

    return delta_r_numpy(eta1, phi1, eta2, phi2)

@njit
def pt_ratio_tauprod(dataset):
    """Computes the pt ratio of tau decay products relative to their parent taus.
    Returns a list of pt ratios for each event."""
    pt_ratio = []
    
    for i in range(0, len(dataset)):
        pt_ratio_event = []
        tauprod = dataset.TauProd[i]
        tau = dataset.Tau[i]
        for tprod in tauprod: 
            tprod_pt = tprod.pt
            tprod_idx = tprod.tauIdx
            tau_pt = tau[tprod_idx].pt
            pt_ratio_event.append(tprod_pt/tau_pt)
        pt_ratio.append(pt_ratio_event)
    return pt_ratio



def InteractionMask(encoder_input, num_pair_features = 4, eps=1e-8, mask_self_interaction=True):
    """
    Computes pairwise interaction features for tau candidates in an event. 
    It calculates four key features: ΔR (spatial separation), kT (transverse momentum-based distance), 
    z (momentum fraction), and m² (invariant mass squared). 
    It applies a mask to remove self-interactions if specified. 
    Returns a tensor containing the interaction features.
    """
    input_seq_len = encoder_input.shape[1]  # (num_events, num_taus, num_features) -> num_taus (6)
    
    logpt = encoder_input[..., 0]
    eta = encoder_input[..., 1]
    phi = encoder_input[..., 2]
    mass = encoder_input[..., 3]
    
    # delta feature
    eta_diff = eta[:, :, np.newaxis] - eta[:, np.newaxis, :]
    phi_diff = delta_phi(phi[:, :, np.newaxis], phi[:, np.newaxis, :])
    delt = np.sqrt(eta_diff**2 + phi_diff**2 + eps)
    lndelta = np.log(delt)

    # kT feature
    pt_a = np.exp(logpt[:, :, np.newaxis])
    pt_b = np.exp(logpt[:, np.newaxis, :])
    min_pt = np.minimum(pt_a, pt_b)
    kt = min_pt * delt
    lnkt = np.log(kt + eps)

    # z feature
    zeta = min_pt / (pt_a + pt_b + eps)
    lnz = np.log(zeta + eps)

    # m2 feature
    m2 = m_2_batch(np.exp(logpt), eta, phi, mass)
    lnm2 = np.log(m2 + eps)

    result = np.stack([lndelta, lnkt, lnz, lnm2], axis=1)

    # Apply a mask to remove self-interactions 
    if mask_self_interaction:
        diag_mask = np.eye(input_seq_len, dtype=bool)
        result[:, :, diag_mask] = 0

    return result


def delta_phi(phi1, phi2):
    """Calculates the difference between phi angles, corrected for the range [-pi, pi]"""
    return (phi1 - phi2 + np.pi) % (2 * np.pi) - np.pi


def m_2_batch(pt, eta, phi, mass):
    """Computes the invariant mass m2 in a vectorized manner for all particles."""
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    E = np.sqrt(px**2 + py**2 + pz**2 + mass**2)

    E_sum = E[:, :, np.newaxis] + E[:, np.newaxis, :]
    p_sum = np.stack([px, py, pz], axis=-1)
    p_sum = p_sum[:, :, np.newaxis, :] + p_sum[:, np.newaxis, :, :]

    return E_sum**2 - np.sum(p_sum**2, axis=-1)


def SVFit_input(dataset, tau_features, MET_features, pairType):
    """
    Prepares input features for SVFit algorithm.
    
    Depending on the pair type ("tauh_tauh", "ele_tauh", or "mu_tauh"), the function extracts and formats 
    tau and MET features from the dataset. 

    The function returns:
    - `svfit_data`: A Pandas DataFrame containing the processed features.
    - `ak_array`: An Awkward Array representation of the same data.
    """
    if pairType == "tau_tau":
        tau = np.stack([ak.to_numpy(dataset.Tau[n]) for n in tau_features], axis=1)
        tau = np.transpose(tau, (0, 2, 1))
        tau = np.reshape(tau, (tau.shape[0], tau.shape[1]*tau.shape[2]))
        MET = np.stack([ak.to_numpy(dataset[n]) for n in MET_features], axis=1)
    
        result = np.concatenate((tau, MET), axis=1)
    
        columns = ["tau1_pt", "tau1_eta", "tau1_phi", "tau1_mass", "DM1",            #tau
                   "tau2_pt", "tau2_eta", "tau2_phi", "tau2_mass", "DM2",            #tau
                   "met_pT" , "met_phi", "met_covXX", "met_covXY", "met_covYY"]      #MET
    else: 
        tau = np.stack([ak.to_numpy(dataset.Tau[n]) for n in tau_features], axis=1)
        tau = np.transpose(tau, (0, 2, 1))
        tau = np.reshape(tau, (tau.shape[0], tau.shape[1]*tau.shape[2]))
        p_features = ['pt', 'eta', 'phi', 'mass']
        if pairType == "ele_tauh":
            collection = "Electron"
        elif pairType == "mu_tauh":
            collection = "Muon"
        p = np.stack([ak.to_numpy(dataset[collection][n]) for n in p_features], axis=1)
        p = np.transpose(p, (0, 2, 1))
        p = np.reshape(p, (p.shape[0], p.shape[1]*p.shape[2]))
        MET = np.stack([ak.to_numpy(dataset[n]) for n in MET_features], axis=1)
    
        result = np.concatenate((p, tau, MET), axis=1)
    
        columns = ["tau1_pt", "tau1_eta", "tau1_phi", "tau1_mass",                   #ele/mu
                   "tau2_pt", "tau2_eta", "tau2_phi", "tau2_mass", "DM2",            #tau
                   "met_pT" , "met_phi", "met_covXX", "met_covXY", "met_covYY"]      #MET

    svfit_data = pd.DataFrame(result, columns = columns)
    ak_array = ak.Array(svfit_data.to_dict(orient='list'))

    return svfit_data, ak_array



def process_feature(data, collection, feature):
    """
    Extracts or assigns default values to a specified feature from a given particle collection.
    It serves for ele_tau/mu_tau training (Electron and Muon collections don't have all the features that Tau has)

    - For certain predefined features (e.g., 'ptCorrPNet', 'rawPNetVSjet'), it returns arrays of zeros.
    - Specific decay mode and tracking-related features are assigned zeros.
    - 'leadTkPtOverTauPt' is assigned ones.
    - All other features are extracted as-is.

    Returns a NumPy array containing the processed feature values.
    """
        
    if feature in ['ptCorrPNet', 'rawPNetVSjet', 'rawDeepTau2018v2p5VSjet']:
        return np.zeros_like(ak.to_numpy(data[collection]['logpt']))
    elif feature == 'charge':
        return ak.to_numpy(data[collection]['charge'])
    elif feature in ['dM_0', 'dM_1', 'dM_2', 'dM_10', 'dM_11', 'leadTkDeltaEta', 'leadTkDeltaPhi']:
        return np.zeros_like(ak.to_numpy(data[collection]['logpt']))
    elif feature == 'leadTkPtOverTauPt':
        return np.ones_like(ak.to_numpy(data[collection]['logpt']))
    else:
        return ak.to_numpy(data[collection][feature])
    


@njit
def match_gen_particle(tau, genparts, delta_r_threshold=0.4):
    """
    Returns the index and deltaR of the closest GenPart to a tau that is either:
    - a b quark from a top quark, or
    - a daughter of a W boson.
    If no match is found within delta_r_threshold, returns (-1, 999.0).
    """
    min_dr = 999.
    min_idx = -1
    for i, gen in enumerate(genparts):
        mother_idx = gen.genPartIdxMother
        if mother_idx < 0:
            continue
        mother = genparts[mother_idx]
        is_b_from_top = abs(gen.pdgId) == 5 and abs(mother.pdgId) == 6
        is_child_of_W = abs(mother.pdgId) == 24
        if is_b_from_top or is_child_of_W:
            dr = delta_r(tau.eta, tau.phi, gen.eta, gen.phi)
            if dr < min_dr:
                min_dr = dr
                min_idx = i
    if (min_idx >= 0) and (min_dr < delta_r_threshold):
        return min_idx, min_dr
    else:
        return -1, 999.
