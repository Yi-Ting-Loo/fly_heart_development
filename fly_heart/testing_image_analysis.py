import inspect
import numpy as np
import matplotlib.cm as cm
import fly_heart.image_analysis as img
import fly_heart.extract_signals as sig

# plot x-axis stage, y-axis R^2 for all ROIs
def process_and_fit(data_folder,
                    subfolder_names,
                    location_names,
                    signal_names,
                    FOLDER,
                    kwargs):
    """
    Process signals in a data folder (for many stages) 
    and get mean and sd of coefficient of determination in a dictionary
    where keys are stages names 
    Args:
        data_folder (string): dataset name 
        subfolder_names (string): classifying the data (likely stage name)
        location_names (string): region names where signals are obtained e.g.,"heart","roi1","roi2"
        signal_names (string): staining names e.g.,"Dapi","Tin594","Tin647"
        FOLDER (string): global folder where all data signals are located
        kwargs (dict): keyword arguments for processing intensities
    """
    mean_R_squared_dict = {}
    sd_R_squared_dict = {}
    for i in range(len(subfolder_names)):
        mean_R_squared_regions = np.zeros(len(location_names))
        sd_R_squared_regions = np.zeros(len(location_names))
        for j in range(len(location_names)):
            dist_dict, raw_signals_dict = sig.extract_signals_dict_subfolder(data_name=data_folder,
                                                                             subfolder_name=subfolder_names[i],
                                                                             location_name=location_names[j],
                                                                             signal_names=signal_names,
                                                                             FOLDER=FOLDER)
            processed_signals_dict = img.processing_fly_heart_signals_stages(raw_signals_dict,
                                                                             dist_dict,
                                                                             kwargs["background_subtract_window"],
                                                                             kwargs["amplitude_window"],
                                                                             kwargs["amplitude_factor"])
            sampled_values_dict, _ = img.signals_dict_to_points_dict(sampling_method="discrete",
                                                                     signals_dict=processed_signals_dict,
                                                                     outlier_factor=kwargs["outlier_factor"],
                                                                     sampling_window=kwargs["sampling_window"])

            _, mean_R_squared_regions[j], sd_R_squared_regions[j] = R_squared_from_dict(sampled_values_dict)
        
        mean_R_squared_dict[subfolder_names[i]] = mean_R_squared_regions
        sd_R_squared_dict[subfolder_names[i]] = sd_R_squared_regions
    return mean_R_squared_dict, sd_R_squared_dict
            
def R_squared_from_dict(sampled_values_dict):
    """
    Obtains coefficient of determination for all data signals in a dictionary
    Returns:
        all_r_squared (array): R_squared for each data in the dictionary
        mean (float)
        standard deviation (float)
    """
    sample_names = list(sampled_values_dict.keys())
    all_r_squared = np.zeros(len(sample_names))
    for i in range(len(sample_names)):
        sampled_readings = sampled_values_dict[sample_names[i]]
        if len(sampled_readings)>0:
            _, pred = fit_linear_line(sampled_readings[0], sampled_readings[1])
            r_squared = evaluate_R_squared(sampled_readings[1], pred)
            all_r_squared[i] = r_squared
    return all_r_squared, np.mean(all_r_squared), np.std(all_r_squared)  

def fit_linear_line(x, data):
    # Reshape x to a 2D array as required by np.linalg.lstsq
    # x_reshaped = x[:, np.newaxis]
    A = np.vstack([x, np.ones(len(x))]).T
    # Solve for the slope using np.linalg.lstsq, with intercept fixed to 0
    slope, intercept = np.linalg.lstsq(A, data)[0]
    # slope, _, _, _ = np.linalg.lstsq(x_reshaped, data, rcond=None)
    # slope = slope[0]
    predicted = slope*x + intercept
    return slope, predicted

def evaluate_R_squared(data, predicted):
    # Total sum of squares
    ss_total = np.sum((data - np.mean(data))**2)
    # Residual sum of squares
    ss_res = np.sum((data - predicted)**2)
    r_squared = 1 - (ss_res / ss_total)
    return r_squared

def linear_line(slope, start, end, npoints):
    x = np.linspace(start, end, npoints)
    return x, slope*x

def r_squared_data(**kwargs):
    sampled_points = img.signal_to_points(**kwargs)
    if len(sampled_points)>0:
        _, pred_data = fit_linear_line(sampled_points[0], sampled_points[1])
        r_squared = evaluate_R_squared(sampled_points[1], pred_data)
        return r_squared
    else:
        return 0

def r_squared_vals(bg_subtract_window_vals, **kwargs):
    r_squared_vals_data = np.array([r_squared_data(background_subtract_window=bg_subtract_window_vals[i], **kwargs) for i in range(len(bg_subtract_window_vals))])
    return r_squared_vals_data

def generate_n_colors(n, colormap="magma"):
    """Generate n distinct colors using a colormap"""
    cmap = cm.get_cmap(colormap, n)
    colors = [cmap(i) for i in range(n)]
    return colors

def filtered_kwargs(function, kwargs_dict):
    """
    Filters kwargs dictionary and take only the necessary args
    Args:
        function 
        kwargs_dict
    Returns:
        filtered_dict
    """
    func_params = inspect.signature(function).parameters # Get the function's parameter names
    filtered_dict = {key: value for key, value in kwargs_dict.items() if key in func_params}
    return filtered_dict