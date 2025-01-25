import numpy as np
import pandas as pd
import os

FOLDER = "Aleyna_data_signals_p2"
def extract_signals_dict(data_name,
                         all_stages_name,
                         location_name,
                         signal_names,
                         folder=FOLDER):
    signals_dict = {}
    dist_dict = {}
    for i in range(len(all_stages_name)):
        dist, signals = extract_signals(data_name,
                                        all_stages_name[i],
                                        location_name,
                                        signal_names,
                                        folder=folder)
        dist_dict[all_stages_name[i]] = dist
        signals_dict[all_stages_name[i]] = signals
    return dist_dict, signals_dict

def extract_signals(data_name, 
                    stage_name, 
                    location_name, 
                    signal_names, 
                    folder=FOLDER):
    # get csv file paths for all genes
    path_lists = file_path_for_genes(data_name, 
                                     stage_name, 
                                     location_name, 
                                     signal_names, 
                                     folder)
    if all(os.path.exists(directory) for directory in path_lists):
        data0 = pd.read_csv(path_lists[0]) 
        column_names = data0.columns.to_list() # get names of columns of csv files
        distance = data0[column_names[0]].to_numpy() # distance array
        signal_list = tuple(pd.read_csv(path_lists[i])[column_names[1]].to_numpy() for i in range(len(path_lists)))
        return distance, signal_list
    else:
        return [], []
    
def file_path_for_genes(data_name, 
                        stage_name, 
                        location_name, 
                        gene_names, 
                        folder):
    # get list of file path
    path_lists = [f"../{folder}/{data_name}/{stage_name}_{gene_names[i]}_{location_name}.csv" for i in range(len(gene_names))]
    return path_lists
    
def quick_normalisation(signal):
    max_val = signal.max()
    min_val = signal.min()
    norm_signal = (signal - min_val) / (max_val - min_val)
    return norm_signal #, max_val, min_val

# def quick_normalisation_signals(signals):
#     """
    
#     """
#     return norm_signals_list