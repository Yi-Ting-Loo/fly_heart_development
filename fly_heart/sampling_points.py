import numpy as np
from scipy.signal import argrelextrema
from scipy.signal import peak_widths

### DISCRETISING AND TAKING MAX OR MIN OF THAT WINDOW
def sample_values_signals_discrete(signals, sampling_window_size):
    """
    Samples readings from a list of signal array
    """
    values = [sample_values_discrete(signals[i], sampling_window_size) for i in range(len(signals))]
    return values

def sample_values_discrete(signal, sampling_window_size):
    """
    Splits the input array into windows of size `window_size` 
    and return values from the window
    Args:
        signal (array): signal intensity
        window_size (int): The size of each window.
    Returns:
        values (array): sampled values of each window.
    """
    truncated_length = (len(signal) // sampling_window_size) * sampling_window_size
    truncated_array = signal[:truncated_length]
    reshaped_array = truncated_array.reshape(-1, sampling_window_size)
    values = np.array([return_values(reshaped_array[i]) for i in range(len(reshaped_array))])
    return values

def return_values(arr):
    fp_idx, fp_val = find_turning_points(arr)
    if len(fp_idx) == 0:
        return arr[-1]
    elif len(fp_idx)>1:
        return np.max(fp_val)
    else:
        return fp_val[0]

def find_turning_points(array):
    if len(array) < 3:
        return array[-1]
    turning_points_idx = np.where((array[1:-1] > array[:-2]) & (array[1:-1] > array[2:]) | 
                                  (array[1:-1] < array[:-2]) & (array[1:-1] < array[2:]))[0] + 1
    turning_points_value = array[turning_points_idx]
    return turning_points_idx, turning_points_value


### OBTAIN PEAK AND TROUGHS OF SIGNAL
def sample_values_signals_peaks(signals):
    """Returns sampled values for list of signals"""
    indices_to_sample = sample_indices_signals(signals)
    values = [signals[i][indices_to_sample] for i in range(len(signals))]
    return indices_to_sample, values

def sample_indices_signals(signals):
    """
    Sampling peaks and troughs index from multiple signals
    Combine all indices for all sampled index
    """
    sampled_indices_list = [sample_indices(signal) for signal in signals]
    all_indices = np.sort(np.concatenate(tuple(sampled_indices_list)))
    return all_indices

def sample_indices(signal):
    """Sampling index for one signal"""
    peak, trough = obtain_peak_trough_indices(signal)
    return np.sort(np.concatenate((peak, trough)))

def obtain_peak_trough_indices(signal):
    """Get indices for peak and troughs from a signal"""
    peak_idx = argrelextrema(signal, np.greater)[0]
    trough_idx = argrelextrema(-signal, np.greater)[0]
    return peak_idx, trough_idx

### USE FWHM TO OBTAIN PEAK AND TROUGHS OF SIGNAL AND THEIR WIDTHS
pixel_size = 0.4143204

def sample_values_signals_peaks_size(signals, rel_height=0.8, wlen=50):
    """
    Samples values from signals and 
    corresponding pixel sizes for each sampled value
    """
    indices, widths = [], []
    for i in range(len(signals)):
        idx, width = sample_value_peak_sizes(signals[i], rel_height, wlen)
        indices.append(idx)
        widths.append(width)
    # combine the indices and obtain the values of signals
    all_indices = np.concatenate(indices)
    all_values = [signals[i][all_indices] for i in range(len(signals))]
    all_widths = np.concatenate(widths)
    return all_values, all_widths

def sample_value_peak_sizes(signal, rel_height=0.8, wlen=50):
    """
    Sample peaks, troughs and corresponding signal value
    """
    peak_idx, peak_info, trough_idx, trough_info = obtain_peaks_troughs_info(signal, rel_height, wlen)
    # merge the indices
    idx = np.concatenate((peak_idx, trough_idx))
    # merge the widths of peaks, troughs
    widths = np.concatenate((peak_info[0], trough_info[0]))
    # get sorted indices of signal_indices 
    sorted_idx = np.argsort(idx)
    # sort the signal indices
    idx = idx[sorted_idx]
    widths = widths[sorted_idx]
    return idx, widths

def obtain_peaks_troughs_info(signal, rel_height=0.8, wlen=50):
    peak_idx = argrelextrema(signal, np.greater)[0]
    peak_info = peak_widths(signal, 
                            peak_idx, 
                            rel_height=rel_height, 
                            wlen=wlen)
    trough_idx = argrelextrema(-signal, np.greater)[0]
    trough_info = peak_widths(-signal, 
                              trough_idx, 
                              rel_height=rel_height, 
                              wlen=wlen)
    return peak_idx, peak_info, trough_idx, trough_info

# def find_fwhm(signal, peak_indices, trough_indices):
#     """
#     Find FWHM given peak and trough indices
#     """
#     fwhm_results = []
#     fwhm_height = []
#     right_crosses = []
#     left_crosses = []
    
#     for peak_idx in peak_indices:
#         # Find the two closest troughs surrounding the peak
#         left_troughs = [t for t in trough_indices if t < peak_idx]
#         right_troughs = [t for t in trough_indices if t > peak_idx]
        
#         left_trough_idx = left_troughs[-1] if left_troughs else 0  # Closest left trough or index 0
#         right_trough_idx = right_troughs[0] if right_troughs else len(signal) - 1  # Closest right trough or last index
        
#         # Choose the higher trough value
#         higher_trough_value = max(signal[left_trough_idx], signal[right_trough_idx])
        
#         # Compute half maximum level
#         half_max = (signal[peak_idx] + higher_trough_value) / 2.0
        
#         # Find left crossing point
#         left_cross_idx = None
#         for i in range(peak_idx, left_trough_idx - 1, -1):
#             if signal[i] <= half_max:
#                 left_cross_idx = i
#                 break
        
#         # Find right crossing point
#         right_cross_idx = None
#         for i in range(peak_idx, right_trough_idx + 1):
#             if signal[i] <= half_max:
#                 right_cross_idx = i
#                 break
        
#         if left_cross_idx is not None and right_cross_idx is not None:
#             fwhm = right_cross_idx - left_cross_idx
#             right_crosses.append(right_cross_idx)
#             left_crosses.append(left_cross_idx)
#             fwhm_results.append(fwhm)
    
#     return fwhm_results