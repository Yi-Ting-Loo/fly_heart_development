import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import minimum_filter
from scipy.fft import rfft, irfft, rfftfreq
import fly_heart.extract_signals as sig
import fly_heart.sampling_points as sampling
import fly_heart.samples_processing as samples

FOLDER = "Aleyna_data_signals_p2"

### FUNCTION TO PROCESS SIGNALS, SAMPLE THEN NORMALISE SAMPLES ACROSS STAGES
def process_signals_and_points_stages(data_name,
                                      all_stages_name,
                                      location_name,
                                      signal_names,
                                      folder=FOLDER,
                                      background_subtract_window=110,
                                      amplitude_window=20,
                                      amplitude_factor=5,
                                      threshold=0.02,
                                      sampling_method="peaks",
                                      **sampling_kwargs):
    """
    From raw signals from across stages to normalised processed samples, stored in a dictionary
    Args:
        data_name (string): name of data folder
        stage_name (string): stage of development
        location_name (string): heart or mesoderm
        signal_names (list of string): list of signal names, first one should be Dapi
        background_subtract_window (int): background subtract window
        amplitude_window (int): window for smoothing signal amplitude
        amplitude_factor (int): threshold for smoothing signals
        sampling_window (int): window size for sampling (in index)
        outlier_factor (float): factor of interquartile range to determine upper threshold
        threshold (float): lower threshold to remove cells without any signals
    Returns:
        Final sampled points stored in dictionary
    """
    points_from_processed_signals, _ = process_signals_to_points_stages(data_name,
                                                                        all_stages_name,
                                                                        location_name,
                                                                        signal_names,
                                                                        folder,
                                                                        background_subtract_window,
                                                                        amplitude_window,
                                                                        amplitude_factor,
                                                                        sampling_method,
                                                                        **sampling_kwargs)
    final_samples_dict = samples.postprocess_signals_dict(points_from_processed_signals,
                                                          all_stages_name,
                                                          signal_names[1:],
                                                          threshold)
    return final_samples_dict

### FUNCTION TO PROCESS ACROSS STAGES AND OBTAIN READINGS
def process_signals_to_points_stages(data_name,
                                     all_stages_name,
                                     location_name,
                                     signal_names,
                                     folder=FOLDER,
                                     background_subtract_window=110,
                                     amplitude_window=20,
                                     amplitude_factor=5,
                                     sampling_method="peaks",
                                     **sampling_kwargs):
    """
    Obtain (2D) scatter points across many stages from raw signals 
    after processing and stored into a dictionary
    Args:
        data_name (string): name of data folder
        stage_name (string): stage of development
        location_name (string): heart or mesoderm
        signal_names (list of string): list of signal names, first one should be Dapi
        background_subtract_window (int): background subtract window
        amplitude_window (int): window for smoothing signal amplitude
        amplitude_factor (int): threshold for smoothing signals
        sampling_window (int): window size for sampling (in index)
        outlier_factor (float): factor of interquartile range to determine upper threshold
    Returns:
        sampled_points
    """
    processed_signals_dict = process_stages(data_name,
                                            all_stages_name,
                                            location_name,
                                            signal_names,
                                            folder,
                                            background_subtract_window,
                                            amplitude_window,
                                            amplitude_factor)
    
    sampling_kwargs["signals_dict"] = processed_signals_dict
    sampled_points_dict, sampled_widths_dict = signals_dict_to_points_dict(sampling_method=sampling_method,
                                                                           **sampling_kwargs)
    return sampled_points_dict, sampled_widths_dict

### FUNCTION TO GET FROM SIGNALS DICTIONARY TO DICTIONARY WITH SAMPLED POINTS
def signals_dict_to_points_dict(sampling_method, **kwargs):
    if sampling_method == "peaks":
        return signals_to_points_dict_peaks(**kwargs)
    else:
        return signals_to_points_dict_discrete(**kwargs)

def signals_to_points_dict_peaks(signals_dict,
                                 outlier_factor,
                                 rel_height=0.8,
                                 wlen=50):
    sampled_values_dict, sampled_widths_dict = {}, {}
    samples_names = list(signals_dict.keys())
    for i in range(len(samples_names)):
        signal_to_sample = signals_dict[samples_names[i]]
        if len(signal_to_sample)>0:
            sampled_values, widths = sampling.sample_values_signals_peaks_size(signal_to_sample,
                                                                               rel_height,
                                                                               wlen)
            filtered_values, filtered_widths = samples.remove_outlier_multiple_arrays(sampled_values, 
                                                                                      widths,
                                                                                      outlier_factor)
            sampled_values_dict[samples_names[i]], sampled_widths_dict[samples_names[i]] = filtered_values, filtered_widths
        else:
            sampled_values_dict[samples_names[i]], sampled_widths_dict[samples_names[i]] = [], []
    return sampled_values_dict, sampled_widths_dict

def signals_to_points_dict_discrete(signals_dict,
                                    outlier_factor,
                                    sampling_window):
    sampled_values_dict, sampled_widths_dict = {}, {}
    samples_names = list(signals_dict.keys())
    for i in range(len(samples_names)):
        signal_to_sample = signals_dict[samples_names[i]]
        if len(signal_to_sample)>0:
            sampled_values = sampling.sample_values_signals_discrete(signal_to_sample, 
                                                                     sampling_window)
            filtered_values = samples.remove_outlier_arrays(sampled_values,
                                                            outlier_factor)
            sampled_values_dict[samples_names[i]], sampled_widths_dict[samples_names[i]] = filtered_values, np.ones_like(filtered_values)

        else:
            sampled_values_dict[samples_names[i]], sampled_widths_dict[samples_names[i]] = [], []
    return sampled_values_dict, sampled_widths_dict

### FUNCTION TO GET FROM RAW DATA TO SCATTER POINTS
def scaled_signal_to_points(data_name,
                            stage_name,
                            location_name,
                            signal_names,
                            background_subtract_window,
                            amplitude_window=20,
                            amplitude_factor=5,
                            sampling_window=10,
                            outlier_factor=2):
    """
    Obtain (2D) scatter points from raw signals after processing
    Args:
        data_name (string): name of data folder
        stage_name (string): stage of development
        location_name (string): heart or mesoderm
        signal_names (list of string): list of signal names, first one should be Dapi
        background_subtract_window (int): background subtract window
        amplitude_window (int): window for smoothing signal amplitude
        amplitude_factor (int): threshold for smoothing signals
        sampling_window (int): window size for sampling (in index)
        outlier_factor (float): factor of interquartile range to determine upper threshold
    Returns:
        sampled_points
    """
    # extract signals
    dist, signals = sig.extract_signals(data_name,
                                        stage_name,
                                        location_name,
                                        signal_names)
    if len(signals)>0: # check if there exist data
        processed_signals = process_fly_heart_signal_scaled(signals,
                                                            dist,
                                                            background_subtract_window,
                                                            amplitude_window,
                                                            amplitude_factor)
        sampled_readings = sampling.sample_values_signals_peaks(processed_signals)
        filtered_readings = samples.remove_outlier_arrays(sampled_readings, outlier_factor)
        return filtered_readings
    
    else: # if no data, return empty list
        return []

### FUNCTION TO PROCESS SIGNAL AND SCALE
def process_stages(data_name,
                   all_stages_name,
                   location_name,
                   signal_names,
                   folder=FOLDER,
                   background_subtract_window=110,
                   amplitude_window=20,
                   amplitude_factor=5):
    """
    Process multiple stages given data details, and store processed signals in a dictionary
    """
    dist_dict, raw_signals_dict = sig.extract_signals_dict(data_name, 
                                                           all_stages_name,
                                                           location_name,
                                                           signal_names,
                                                           folder)
    processed_signals_dict = processing_fly_heart_signals_stages(raw_signals_dict,
                                                                 dist_dict,
                                                                 background_subtract_window,
                                                                 amplitude_window,
                                                                 amplitude_factor)
    return processed_signals_dict

def processing_fly_heart_signals_stages(raw_signals_dict,
                                        distances_dict,
                                        background_subtract_window=80,
                                        amplitude_window=20,
                                        amplitude_factor=5):
    """
    Process and scale raw signals stored in a dictionary, 
    and returns a dictionary of processed signals
    """
    all_stages_name = list(raw_signals_dict.keys())
    processed_signals_dict = {}
    for j in range(len(all_stages_name)):
        dist, raw_signals_list = distances_dict[all_stages_name[j]], raw_signals_dict[all_stages_name[j]]
        if len(dist)>0:
            processed_signals = process_fly_heart_signal_scaled(raw_signals_list,
                                                                dist,
                                                                background_subtract_window,
                                                                amplitude_window,
                                                                amplitude_factor)
            processed_signals_dict[all_stages_name[j]] = processed_signals
        else:
            processed_signals_dict[all_stages_name[j]] = []
    return processed_signals_dict

def process_fly_heart_signal_scaled(signal_list, 
                                    distance,
                                    background_subtract_window=80,
                                    amplitude_window=20,
                                    amplitude_factor=5):
    """
    Process (smooth, normalise, background subtract)
    signals from drosophila heart cells data
    Args:
        signal_list (list of array): list of length n
        where first array is Dapi signal (used for normalisation)
        distance (array): space discretisation
        background_subtract_window (int): window for minimum filter
        amplitude_window (int): window to smooth amplitude vs freq plot for smoothing
        amplitude_factor (float): factor of median of amplitudes 
        to determine threshold for smoothing
    Returns:
        scaled_signal_list (list of array of length n-1)
    """
    # smooth signals
    smoothed_signals = smooth_signals_list(signal_list,
                                           distance,
                                           amplitude_window,
                                           amplitude_factor)
    # normalise signals 
    norm_signals = normalise_signals(smoothed_signals)

    # background subtract signals
    corrected_signals = background_subtract_signals(norm_signals,
                                                    background_subtract_window)
    
    # scale signal with original signal
    original_gene_signals = signal_list[1:]
    scaled_signals = scale_signals_list(corrected_signals, original_gene_signals)

    return scaled_signals

### FUNCTION TO PROCESS SIGNAL
def process_fly_heart_signal(signal_list, 
                             distance,
                             background_subtract_window=80,
                             amplitude_window=20,
                             amplitude_factor=5):
    """
    Process (smooth, normalise, background subtract)
    signals from drosophila heart cells data
    Args:
        signal_list (list of array): list of length n
        where first array is Dapi signal (used for normalisation)
        distance (array): space discretisation
        background_subtract_window (int): window for minimum filter
        amplitude_window (int): window to smooth amplitude vs freq plot for smoothing
        amplitude_factor (float): factor of median of amplitudes 
        to determine threshold for smoothing
    Returns:
        processed_signal_list (list of array of length n-1)
    """
    # smooth signals
    smoothed_signals = smooth_signals_list(signal_list,
                                           distance,
                                           amplitude_window,
                                           amplitude_factor)
    # normalise signals 
    norm_signals = normalise_signals(smoothed_signals)
    # norm_signals = smoothed_signals[1:]
    # background subtract signals
    corrected_signals = background_subtract_signals(norm_signals,
                                                    background_subtract_window)
    
    return corrected_signals

### FUNCTION TO SCALE FINAL SIGNAL
def scale_signals_list(processed_signal_list, original_signals):
    scaled_signal_list = [scale_signals(processed_signal_list[i], original_signals[i]) for i in range(len(processed_signal_list))]
    return scaled_signal_list

def scale_signals(processed_signal, original_signal):
    scaled_signal = processed_signal / np.mean(original_signal)
    return scaled_signal

### FUNCTIONS FOR BACKGROUND SUBTRACTION
def background_subtract_signals(signals, window_size):
    corrected_list = [background_subtract(signals[i], window_size) for i in range(len(signals))]
    return corrected_list

def background_subtract(signal, window_size):
    background = minimum_filter(signal, size=window_size)
    corrected = signal - background
    return corrected

### FUNCTIONS FOR SMOOTHING
def smooth_signals_list(signal_list, 
                        distance, 
                        window_size=20, 
                        factor=2):
    """
    Smooth multiple signals from a list
    Args:
        signal_list (list of arrays of length N): list containing arrays of noisy signals
        distance (array of length N): space discretisation of signal
        window_size (int): window size (in index) for smoothing amplitude (from fourier transform)
        factor (int): factor of median of amplitude to determine threshold (for reconstructing signal)
    Returns:
        smoothed_signal_list (list of array): list of smoothed signals of size N
    """
    N = len(distance)
    smoothed_signals = [smooth_signal(signal_list[i], 
                                      distance, 
                                      N, 
                                      window_size, 
                                      factor) for i in range(len(signal_list))]
    return smoothed_signals

def smooth_signal(signal, 
                  distance, 
                  N, 
                  window_size=20, 
                  factor=2):
    """
    Smooth signal given noisy signals with some periodic oscillations
    Args:
        signal (array): noisy signal
        distance (array): space discretization of signal
        N (int): size of output smoothed signal
        window_size (int): window size (in index) for smoothing amplitude (from fourier transform)
        factor (int): factor of median of amplitude to determine threshold (for reconstructing signal)
    Returns:
        smoothed_signal (array of size N)
    """
    ft, amps, _ = fourier_transform(signal, distance) # fourier transform the signal
    index = thresholding_frequency(amps, window_size, factor)
    smoothed = reconstruct_signal(ft, index, N)
    return smoothed

# smooth signals using fourier transform
def fourier_transform(signal, distance):
    """
    Fourier transform a signal in space
    Args:
        signal (array): signal in numpy array
    Returns:
        fourier_transform (array)
        amplitudes (array)
        frequencies (array)
    """
    N = len(signal) # length of signal
    dx = distance[1] - distance[0] # discretisation of signal
    freq = rfftfreq(N, dx)
    ft = rfft(signal)
    amps = (2/N) * np.abs(ft)
    return ft, amps, freq

def thresholding_frequency(amplitude, window_size, factor):
    """
    Find the threshold on frequency to reconstruct signal
    Args:
        amplitude (array of length N): amplitude of frequency contributions
        window_size (int): window size (in index) for smoothing amplitude
        factor (int): factor of median of amplitude to determine threshold
    Returns:
        index (index of maximum frequency to reconstruct signal)
    """
    amp_median = np.median(amplitude)
    # smooth the amplitude of frequencies
    amp_smoothed = np.convolve(amplitude, np.ones(window_size)/window_size, mode='same')
    # obtain index where the smoothed amplitude goes under value depending on median of amplitude
    index = np.argwhere(amp_smoothed < factor*amp_median)[0][0] 
    return index

def reconstruct_signal(fourier_transform, index, N):
    """
    Reconstruct signal using contributions of low frequency only
    Args:
        fourier_transform (array of fourier transform coefficients)
        index (int): maximum index in fourier transform array to reconstruct signal
        N (int): length of array of original signal and output signal
    Returns:
        reconstructed_signal (array): length of array of reconstructed signal
    """
    fourier_transform[index:] = 0
    reconstructed_signal = irfft(fourier_transform, N)
    return reconstructed_signal

##  FUNCTIONS FOR NORMALISING BY DAPI SIGNALS
def normalise_signals(signals):
    """
    Normalise signals by the first array in the list
    Args:
        signals (list): first array is Dapi signal
    Returns:
        normalised signals (list of length (len(signals)-1)): list of normalised signals
    """
    dapi_signal = signals[0]
    norm_signals = [normalise_signal_dapi(signals[i], dapi_signal) for i in range(1, len(signals))]
    return norm_signals

def normalise_signal_dapi(signal, dapi_signal):
    factor_dapi = dapi_signal / np.mean(dapi_signal)
    norm_signal = signal / factor_dapi
    return norm_signal