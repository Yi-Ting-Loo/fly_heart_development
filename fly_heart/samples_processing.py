import numpy as np

### FUNCTIONS TO POSTPROCESS SIGNAL READINGS
def postprocess_signals_dict(sampled_values_dict,
                             all_stages_name,
                             gene_names,
                             threshold,
                             return_idx=False):
    """
    Given a dictionary of sampled values across stages, 
    normalise, then remove low signals.
    Args:
        sampled_values_dict (dict): values sampled from processed signals
        all_stages_name (list of strings): list of stage name which correspond to keys of dictionary
        gene_names (list of strings): list of gene names
        threshold (float)
    Returns:
        Postprocessed signals dictionary
    """
    normalised_samples_dict = normalise_values_dict(sampled_values_dict,
                                                    all_stages_name,
                                                    gene_names)
    if return_idx:
        filtered_samples_dict, indices_dict = remove_off_cells_dict(normalised_samples_dict, 
                                                                    all_stages_name,
                                                                    threshold,
                                                                    return_idx=True)
        return filtered_samples_dict, indices_dict
    else:
        filtered_samples_dict = remove_off_cells_dict(normalised_samples_dict, 
                                                      all_stages_name,
                                                      threshold,
                                                      return_idx=False)
        return filtered_samples_dict

def normalise_values_dict(sampled_values_dict,
                          all_stages_name,
                          gene_names):
    """
    Given a dictionary of sampled values across stages, 
    Normalise with the maximum value
    """
    max_readings = max_readings_from_dict(sampled_values_dict,
                                          all_stages_name,
                                          gene_names)
    normalised_readings_dict = {}
    for i in range(len(all_stages_name)):
        sampled_readings = sampled_values_dict[all_stages_name[i]]
        if len(sampled_readings)>0:
            normalised_readings = [sampled_readings[i] / max_readings[i] for i in range(len(gene_names))]
            normalised_readings_dict[all_stages_name[i]] = normalised_readings
        else:
            normalised_readings_dict[all_stages_name[i]] = []
    return normalised_readings_dict

def remove_off_cells_dict(sampled_values_dict, 
                          all_stages_name,
                          threshold,
                          return_idx=False):
    """
    Given a dictionary of sampled signal values (normalised),
    remove cells with low signal values for all genes
    """
    filtered_cells_dict = {}
    indices_dict = {}
    for i in range(len(all_stages_name)):
        sampled_values = sampled_values_dict[all_stages_name[i]]
        if len(sampled_values)>0:
            filtered_cells_dict[all_stages_name[i]], indices_dict[all_stages_name[i]] = remove_off_cells(sampled_values,
                                                                                                        threshold)
        else:
            filtered_cells_dict[all_stages_name[i]], indices_dict[all_stages_name[i]] = [], []
    
    if return_idx:
        return filtered_cells_dict, indices_dict
    else:
        return filtered_cells_dict

def remove_off_cells(points_list, threshold):
    """
    Remove points if all signal readings for the point is 
    less than a threshold
    Args:
        points (list of arrays of same length): signal readings
        prop_threshold: proportion of median value to calculate threshold value
    Return:
        filtered_points (list of array of reduced length)
    """
    labelled_arrays = label_low_signal_list(points_list, threshold)
    valid_idx = choose_indices_to_keep(labelled_arrays)
    filtered_arrays =[signal[valid_idx] for signal in points_list]
    return filtered_arrays, valid_idx

def choose_indices_to_keep(label_arrays):
    stacked = np.stack(label_arrays)
    indices_to_keep = np.any(stacked, axis=0)
    return indices_to_keep

def label_low_signal_list(arrays, threshold):
    label_arrays = [label_low_signal(arrays[i], threshold) for i in range(len(arrays))]
    return label_arrays

def label_low_signal(array, threshold):
    """
    Return labelling array
    True if value is lower than threshold value
    Args:
        array: numpy array of signal readings
        prop_threshold: proportion of median value to calculate threshold value
    Return:
        labelling_array: True for values above threshold, False otherwise
    """
    labelling_array = array > threshold
    return labelling_array

def remove_outlier(readings, factor):
    """
    Returns array labelling of the readings
    True if not an outlier
    False if an outlier
    """
    IQ3 = np.percentile(readings, 75)
    IQ1 = np.percentile(readings, 25)
    threshold = IQ3 + factor*(IQ3-IQ1)
    labelled = readings < threshold
    return labelled

def remove_outlier_arrays(readings_list, factor):
    n_arrays = len(readings_list)
    for i in range(n_arrays):
        label = remove_outlier(readings_list[i], factor)
        readings_list = [readings[label] for readings in readings_list]
    return readings_list

def remove_outlier_multiple_arrays(readings_list,
                                   width_array,
                                   factor):
    n_arrays = len(readings_list)
    for i in range(n_arrays):
        label = remove_outlier(readings_list[i], factor)
        readings_list = [readings[label] for readings in readings_list]
        width_array = width_array[label]
    return readings_list, width_array

def max_readings_from_dict(readings_dict, 
                           all_stages, 
                           gene_names):
    """
    From readings of genes, return the maximum value for the same genes
    Args:
        readings_dict (dict): dictionary containing list of readings for each stage
    Returns
        max_reading (tuple): maximum value of each gene across all stage
    """

    max_vals = np.zeros((len(gene_names), len(all_stages)))
    for i in range(len(all_stages)):
        readings_list = readings_dict[all_stages[i]]
        if len(readings_list)>0:
            max_val = np.array([np.max(readings_list[j]) for j in range(len(gene_names))])
            max_vals[:, i] = max_val
        else:
            max_vals[:, i] = np.zeros(len(gene_names))
    return np.max(max_vals, axis=1)

def minmax_of_array_lists(list_of_array):
    """Compute the min and max from a list of array for plotting"""
    minimum_value = np.min(np.array([np.min(list_of_array[i]) for i in range(len(list_of_array))]))
    maximum_value = np.max(np.array([np.max(list_of_array[i]) for i in range(len(list_of_array))]))
    return minimum_value, maximum_value

## FUNCTIONS TO DETECT OUTLIER THRESHOLD AND NORMALISE GENES TO UPPER THRESHOLD
def correct_outlier_values_dict(samples_dict, gene_outlier_values, normalise=True):
    """
    From dictionary of samples with list of arrays, detect outliers.
    Bring values above threshold to the threshold value
    """
    corrected_outlier_dict = {}
    samples_names = list(samples_dict.keys())
    for i in range(len(samples_names)):
        sample_signals = samples_dict[samples_names[i]]
        corrected_outlier_dict[samples_names[i]] = correct_outlier_list(sample_signals, gene_outlier_values, normalise)
    return corrected_outlier_dict

def correct_outlier_list(array_list, threshold_values, normalise):
    corrected_list = [correct_outlier(array_list[i], threshold_values[i], normalise) for i in range(len(array_list))]
    return corrected_list

def correct_outlier(array, threshold, normalise):
    correct_by_outlier = np.clip(array, a_min=None, a_max=threshold)
    if normalise:
        correct_by_outlier = correct_by_outlier / threshold
    return correct_by_outlier

def detect_outlier_threshold_genes(gene_values_dict, factor):
    """
    Obtain values of outlier threshold for each gene
    If outlier threshold larger than maximum then return outlier threshold, else use maximum value
    """
    gene_names = list(gene_values_dict.keys())
    gene_outlier_value = np.zeros(len(gene_values_dict))
    for i in range(len(gene_names)):
        gene_readings = gene_values_dict[gene_names[i]]
        gene_combined_stages = np.concatenate(gene_readings) # group into one array
        outlier_thresh_value = iqr_outlier_thresholds(gene_combined_stages, factor)
        if np.max(gene_combined_stages)> outlier_thresh_value:
            gene_outlier_value[i] = outlier_thresh_value
        else:
            gene_outlier_value[i] = np.max(gene_combined_stages)
    return gene_outlier_value

def iqr_outlier_thresholds(data, factor):
    """Detect outlier threshold value from an array of data given factor"""
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    upper = q3 + factor * iqr
    return upper

# GROUP ALL SAMPLED VALUES FROM ONE GENE
def sample_to_gene_dict(samples_dict, gene_names):
    """From dictionary with sample names as keys, transform to genes as keys"""
    samples_names = list(samples_dict.keys())
    gene_values_dict = {}
    for i in range(len(gene_names)):
        all_values = []
        for j in range(len(samples_names)):
            gene_values = samples_dict[samples_names[j]][i]
            all_values.append(gene_values)
        gene_values_dict[gene_names[i]] = all_values
    return gene_values_dict