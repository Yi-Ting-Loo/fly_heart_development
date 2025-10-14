import numpy as np
import pandas as pd
import os

FOLDER = "Aleyna_data_signals_p2"

def extract_signals_dict_subfolder(data_name,
                                   subfolder_name,
                                   location_name,
                                   signal_names,
                                   FOLDER):
    """
    Extract data into dictionary from multiple folders located in:
    samples_path="../FOLDER/data_name/subfolder_name"
    The files will have a name of format:
    file_names=f"{sample_name}_{subfolder_name}_{signal_name}_{location_name}.csv"
    """
    # path for sample folders
    samples_path = f"../{FOLDER}/{data_name}/{subfolder_name}"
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

# get background value
def obtain_background_values_dict(data_name,
                                  all_stages_name,
                                  signal_names,
                                  folder=FOLDER):
    """Obtain background values from images"""
    background_value_dict = {}
    for i in range(len(all_stages_name)):
        # get signal values
        bg_signal_list = extract_bg_value(data_name,
                                          all_stages_name[i],
                                          signal_names,
                                          folder=folder)
        background_value_dict[all_stages_name[i]] = bg_signal_list
    return background_value_dict

def extract_bg_value(data_name,
                     stage_name,
                     signal_names,
                     folder=FOLDER):
    path_list = file_path_for_genes(data_name,
                                    stage_name,
                                    "bg",
                                    signal_names,
                                    folder)
    _, signal_list = extract_signal_from_paths(path_list)
    bg_value_list = [mean_lowest_values(signal_list[i]) for i in range(len(signal_list))]
    return bg_value_list

def mean_lowest_values(array):
    arr = np.sort(array)
    n = len(arr)
    count = max(1, int(n * 0.5))
    lowest_values = array[:count]
    return np.mean(lowest_values)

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

def rename_column_in_csvs(path: str, column_name_to_change: str, new_column_name: str):
    """
    Loops through CSV files in a given folder, renames a specified column, and saves the files with the same names.
    
    :param path: Folder containing CSV files
    :param column_name_to_change: Column name to be changed
    :param new_column_name: New column name
    """
    for filename in os.listdir(path):
        if filename.endswith(".csv"):  # Process only CSV files
            file_path = os.path.join(path, filename)
            
            try:
                df = pd.read_csv(file_path)
                
                if column_name_to_change in df.columns:
                    df.rename(columns={column_name_to_change: new_column_name}, inplace=True)
                    df.to_csv(file_path, index=False)  # Save back to the same file
                    print(f"Updated: {filename}")
                else:
                    print(f"Column '{column_name_to_change}' not found in {filename}")
            except Exception as e:
                print(f"Error processing {filename}: {e}")

def get_list_of_samples_in_stage(stage_name, folder_path):
    """
    Get a list of sample names in a given folder.
    """
    all_sample_names = set()
    for filename in os.listdir(folder_path):
        if stage_name in filename and filename.endswith(".csv"):
            # split the filename by underscores
            parts = filename.split("_")
            if len(parts) >= 2:
                result = "_".join(parts[:2])
                all_sample_names.add(result)
    return list(all_sample_names)

