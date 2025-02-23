import numpy as np
import pandas as pd
import os


FOLDER = "Aleyna_data_signals_p2"

def extract_signals_dict_subfolder(data_name,
                                   folder_name,
                                   subfolder_name,
                                   location_name,
                                   signal_names,
                                   FOLDER):
    """
    Extract data into dictionary from multiple folders located in:
    samples_path="../FOLDER/data_name/folder_name/subfolder_name"
    The files will have a name of format:
    file_names=f"{sample_name}_{subfolder_name}_{signal_name}_{location_name}.csv"
    """
    # path for sample folders
    samples_path = f"../{FOLDER}/{data_name}/{folder_name}/{subfolder_name}"
    # list names of subfolders
    sample_names = os.listdir(samples_path)

    dist_dict = {}
    signals_dict = {}
    for name in sample_names:
        file_names = [f"{name}_{subfolder_name}_{signal}_{location_name}.csv" for signal in signal_names]
        path_list = [os.path.join(os.path.join(samples_path, name), file) for file in file_names]
        dist, signals = extract_signal_from_paths(path_list)
        dist_dict[name], signals_dict[name] = dist, signals
    return dist_dict, signals_dict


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
    path_list = file_path_for_genes(data_name, 
                                    stage_name, 
                                    location_name, 
                                    signal_names, 
                                    folder)
    distance, signal_list = extract_signal_from_paths(path_list)
    return distance, signal_list
    
def extract_signal_from_paths(path_list):
    """Extract signals from a list of path containing signals from the same sample"""
    if all(os.path.exists(directory) for directory in path_list):
        data0 = pd.read_csv(path_list[0]) 
        column_names = data0.columns.to_list() # get names of columns of csv files
        distance = data0["Distance_(microns)"].to_numpy() # distance array
        signal_list = tuple(pd.read_csv(path_list[i])["Gray_Value"].to_numpy() for i in range(len(path_list)))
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