# Imports
import sys
import os
import awkward as ak
import numpy as np
import argparse
import uproot
from utils_lfv import _pad, compute_new_features, compute_invariant_masses, mu_tauh_preprocessing, ele_tauh_preprocessing, InteractionMask, mass_plot, store_gen_plus_jets, process_feature

# Parse arguments
parser = argparse.ArgumentParser('Running Custom NanoAODs pre-processing for Tau Pair Mass Transformer input making.')
#parser.add_argument('-i', '--input', type=str, default='/eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/GluGlu-LFV-HToMuTau/38b6ded6-9b99-432d-bfe0-13c00bb88ba9.root', help='Input file')
parser.add_argument('-i', '--input', type=str, default='/eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/VBF-LFV-HToMuTau/7a159674-55a6-4b87-a594-54a9912b6f13.root', help='Input file')
parser.add_argument('-p', '--pairType', type=str, default='mu_tauh', help='pairType')
parser.add_argument('-t', '--true_tau', type=str2bool, default=True, help='Search for true or fake taus')
args = parser.parse_args()

filepath = args.input
parts = filepath.split('/')
sample = parts[-2]
root_file = parts[-1][:-5]
pairType = args.pairType

#base_folder = '/eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/GluGlu-LFV-HToMuTau/'
#base_folder = '/eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/WtoTauNu-2Jets/'
base_folder = '/eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/TTto2L2Nu/'
#base_folder = '/eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/VBF-LFV-HToMuTau/
#base_folder = '/eos/user/c/cmartinp/MassRegressor/TauPairMassTransformer/data/Run3/2024/VBF-LFV-HToMuTau_ext/'

os.makedirs(base_folder, exist_ok=True)
os.makedirs(base_folder+'/JOBS', exist_ok=True)
os.makedirs(base_folder+'/DATA', exist_ok=True)
os.makedirs(base_folder+'/PLOTS', exist_ok=True)
os.makedirs(base_folder+'/LOGS', exist_ok=True)


columns_to_load = ["Tau_pt", "Tau_eta", "Tau_phi", "Tau_mass", "Tau_decayMode", "Tau_genPartFlav", "Tau_genPartIdx",             
                  "Tau_dxy", "Tau_dz", "Tau_ptCorrPNet", "Tau_rawPNetVSjet", "Tau_rawDeepTau2018v2p5VSjet", "Tau_charge", 
                  "Tau_leadTkDeltaEta", "Tau_leadTkDeltaPhi", "Tau_leadTkPtOverTauPt",                                           # Tau collection                                                      
                  "Electron_pt", "Electron_eta", "Electron_phi", "Electron_mass", "Electron_genPartFlav", "Electron_genPartIdx", # Electron collection
                  "Electron_dxy", "Electron_dz", "Electron_charge",
                  "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_genPartFlav", "Muon_genPartIdx",                         # Muon collection      
                  "Muon_dxy", "Muon_dz", "Muon_charge",                             
                  "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_mass", "GenPart_pdgId", "GenPart_genPartIdxMother",       # GenPart collection
                  "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass",                                                                    # Jet collection
                  "GenVisTau_*", "TauProd*"]                                                                                     # Others   
columns_to_load.append("PFMET*" if '2024' in filepath else "MET*")

max_num_tau_products = 10
max_num_jets = 3
tauprod_features = ['logpt', 'eta', 'phi', 'pt_ratio', 'tauIdx_new', 'is_ele', 'is_mu', 'is_pho', 'is_pi', 'is_k']
p_features = ['logpt', 'eta', 'phi', 'mass', 'dxy', 'dz', 'charge'] 
tau_features = ['logpt', 'eta', 'phi', 'mass', 'dxy', 'dz', 'ptCorrPNet', 'rawPNetVSjet', 'rawDeepTau2018v2p5VSjet', 'charge', 
                'dM_0', 'dM_1', 'dM_2', 'dM_10', 'dM_11', 'leadTkDeltaEta', 'leadTkDeltaPhi', 'leadTkPtOverTauPt'] 
jet_features = ['logpt', 'eta', 'phi', 'mass'] 
extra_variables = ['inv_mass_reco', 'inv_mass_target']
if 'MET*' in columns_to_load:
    met_features = ['MET_logpt', 'MET_phi', 'MET_covXX', 'MET_covXY', 'MET_covYY', 'MET_significance', 'MET_sumEt', 'MET_sumPtUnclustered']
elif 'PFMET*' in columns_to_load:
    met_features = ['PFMET_logpt', 'PFMET_phi', 'PFMET_covXX', 'PFMET_covXY', 'PFMET_covYY', 'PFMET_significance', 'PFMET_sumEt', 'PFMET_sumPtUnclustered']

#____________________________________________________________________________________________________

log_file = base_folder + "/LOGS/Log_" + str(pairType) + "_" + str(root_file) + '.txt'
mass_plot_file = base_folder  + "/PLOTS/gen_reco_invmass_" + str(pairType) + "_" + str(root_file) +".png"


with open(log_file, "w") as file:
    sys.stdout = file

    num_cores = os.cpu_count()

    data = []
    gen_objects = []

    for data_chunk in uproot.iterate(
        filepath + ":Events", 
        filter_name=columns_to_load, 
        step_size=10000,  
        how="zip", 
        num_workers=num_cores
    ):

        if pairType == "mu_tauh": 
            collection = "Muon"
            indices_chunk, mask_mu_chunk, mask_tau_chunk, mask_tauprods_chunk = mu_tauh_preprocessing(data_chunk)   
            data_chunk = data_chunk[indices_chunk]
            data_chunk["Muon"] = data_chunk["Muon"][mask_mu_chunk]

            print(f"Chunk processed with {len(data_chunk)} events after mu-tauh preselection.")

        elif pairType == "ele_tauh": 
            collection = "Electron"
            indices_chunk, mask_ele_chunk, mask_tau_chunk, mask_tauprods_chunk = ele_tauh_preprocessing(data_chunk)    
            data_chunk = data_chunk[indices_chunk]
            data_chunk["Electron"] = data_chunk["Electron"][mask_ele_chunk]

            print(f"Chunk processed with {len(data_chunk)} events after ele-tauh preselection.")

        data_chunk["Tau"] = data_chunk["Tau"][mask_tau_chunk]
        data_chunk["TauProd"] = data_chunk["TauProd"][mask_tauprods_chunk]
        
        
        #jets and gen_objects
        indices_chunk_gen, gen_objects_chunk, sel_jets_chunk = store_gen_plus_jets(data_chunk, pairType)
        data_chunk = data_chunk[indices_chunk_gen]
        print(f"Chunk processed with {len(data_chunk)} events after gen object preselection.")
        data_chunk = compute_new_features(data_chunk, sel_jets_chunk, pairType)
        gen_objects.append(gen_objects_chunk)
        data.append(data_chunk)
    
 
    data = np.concatenate(data)
    gen_objects = sum(gen_objects, [])
    print("Events with at least 1 gen matched lepton and 1 gen matched tau with pt > 20 GeV: {count}".format(count = len(data)))
    inv_mass_reco, inv_mass_tar = compute_invariant_masses(data, gen_objects, pairType)
    mask = inv_mass_tar > 5
    data = data[mask]
    gen_objects = np.array(gen_objects)[mask]  
    inv_mass_reco = inv_mass_reco[mask]
    inv_mass_tar = inv_mass_tar[mask]
    mass_plot(inv_mass_reco, inv_mass_tar, mass_plot_file)

    # ____________________________________________________SAVE OUTPUTS_________________________________________________________

    x_tau = np.stack([ak.to_numpy(data.Tau[n]) for n in tau_features], axis=1)
    x_tau = np.transpose(x_tau, (0, 2, 1))
    x_met = np.stack([ak.to_numpy(data[n]) for n in met_features], axis=1)
    x_met = x_met.reshape((x_met.shape[0], 1, x_met.shape[1]))
    x_jets = np.stack([ak.to_numpy(_pad(data.Jet[n], maxlen = max_num_jets)) for n in jet_features], axis=1)
    x_jets = np.transpose(x_jets, (0, 2, 1))
    x_tauprod = np.stack([ak.to_numpy(_pad(data.TauProd[n], maxlen= max_num_tau_products)) for n in tauprod_features], axis=1)
    x_tauprod = np.transpose(x_tauprod, (0, 2, 1))

    x_p = np.stack(
        [process_feature(data, collection, feature) for feature in tau_features], 
        axis=1
    )
    x_p = np.transpose(x_p, (0, 2, 1))
    
    target = np.array([[[subsublist[0]] for subsublist in sublist] for sublist in gen_objects])  

    x_taus = np.concatenate((x_tau, x_p), axis=1) # concatenate tau and lepton
    print("Tau Input: ", x_taus.shape) #x[0][0] = tau, x[0][1] = lepton
    print("MET Input: ", x_met.shape)
    print("Jet Input: ", x_jets.shape)
    print("TauProd Input: ", x_tauprod.shape)
    print("GenPart Input: ", target.shape)   
    print("Reco Mass Input: ", inv_mass_reco.shape)
    print("Gen Mass Input: ", inv_mass_tar.shape)  


    np.savez(base_folder + "/DATA/" + pairType + "_" + root_file + ".npz", 
         x_taus = x_taus, x_tauprod = x_tauprod, x_met = x_met, x_jets = x_jets, target = target,
         inv_mass_reco = inv_mass_reco, inv_mass_tar = inv_mass_tar)
    print(f"Preprocessed data saved to /DATA/{pairType}_{root_file}.npz")


    sys.stdout = sys.__stdout__

print(f"Log saved in {log_file}.")
