import numpy as np
import pandas as pd
import os

FOLDER = "Aleyna_data_signals_p2"
def file_path_for_genes(data_name, 
                        stage_name, 
                        location_name, 
                        gene_names, 
                        folder):
    # get list of file path
    path_lists = [f"../{folder}/{data_name}/{stage_name}_{gene_names[i]}_{location_name}.csv" for i in range(len(gene_names))]
    return path_lists

def extract_gene_signals(data_name, 
                         stage_name, 
                         location_name, 
                         gene_names, 
                         folder=FOLDER):
    # get csv file paths for all genes
    path_lists = file_path_for_genes(data_name, 
                                     stage_name, 
                                     location_name, 
                                     gene_names, 
                                     folder)
    if all(os.path.exists(directory) for directory in path_lists):
        data0 = pd.read_csv(path_lists[0]) 
        column_names = data0.columns.to_list() # get names of columns of csv files
        distance = data0[column_names[0]].to_numpy() # distance array
        signal_list = tuple(pd.read_csv(path_lists[i])[column_names[1]].to_numpy() for i in range(len(path_lists)))
        return distance, signal_list
    else:
        return [], []
    
def quick_normalisation(signal):
    norm_signal = (signal - signal.min()) / (signal.max() - signal.min())
    return norm_signal