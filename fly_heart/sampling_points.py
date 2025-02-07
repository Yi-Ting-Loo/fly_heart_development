import numpy as np
from scipy.signal import argrelextrema
from scipy.signal import peak_widths

# simple algorithm to obtain peak and troughs only for sampling
def obtain_peak_trough_indices(signal):
    """Get indices for peak and troughs from a signal"""
    peak_idx = argrelextrema(signal, np.greater)[0]
    trough_idx = argrelextrema(-signal, np.greater)[0]
    return peak_idx, trough_idx

def sample_indices(signal):
    """Sampling index for one signal"""
    peak, trough = obtain_peak_trough_indices(signal)
    return np.sort(np.concatenate((peak, trough)))

def sample_indices_signals(signals):
    """
    Sampling peaks and troughs index from multiple signals
    Combine all indices for all sampled index
    """
    sampled_indices_list = [sample_indices(signal) for signal in signals]
    all_indices = np.sort(np.concatenate(tuple(sampled_indices_list)))
    return all_indices

def sample_values_signals(signals):
    """Returns sampled values for list of signals"""
    indices_to_sample = sample_indices_signals(signals)
    values = [signals[i][indices_to_sample] for i in range(len(signals))]
    return indices_to_sample, values

### USE FWHM to scale the number of sampled points
pixel_size = 0.4143204

def obtain_peaks_troughs_info(signal, rel_height):
    peak_idx = argrelextrema(signal, np.greater)[0]
    peak_info = peak_widths(signal, peak_idx, rel_height=rel_height)
    trough_idx = argrelextrema(-signal, np.greater)[0]
    trough_info = peak_widths(-signal, trough_idx, rel_height=rel_height)
    return peak_idx, peak_info, trough_idx, trough_info

def find_fwhm(signal, peak_indices, trough_indices):
    """
    Find FWHM given peak and trough indices
    """
    fwhm_results = []
    right_crosses = []
    left_crosses = []
    
    for peak_idx in peak_indices:
        # Find the two closest troughs surrounding the peak
        left_troughs = [t for t in trough_indices if t < peak_idx]
        right_troughs = [t for t in trough_indices if t > peak_idx]
        
        left_trough_idx = left_troughs[-1] if left_troughs else 0  # Closest left trough or index 0
        right_trough_idx = right_troughs[0] if right_troughs else len(signal) - 1  # Closest right trough or last index
        
        # Choose the higher trough value
        higher_trough_value = max(signal[left_trough_idx], signal[right_trough_idx])
        
        # Compute half maximum level
        half_max = (signal[peak_idx] + higher_trough_value) / 2.0
        
        # Find left crossing point
        left_cross_idx = None
        for i in range(peak_idx, left_trough_idx - 1, -1):
            if signal[i] <= half_max:
                left_cross_idx = i
                break
        
        # Find right crossing point
        right_cross_idx = None
        for i in range(peak_idx, right_trough_idx + 1):
            if signal[i] <= half_max:
                right_cross_idx = i
                break
        
        if left_cross_idx is not None and right_cross_idx is not None:
            fwhm = right_cross_idx - left_cross_idx
            right_crosses.append(right_cross_idx)
            left_crosses.append(left_cross_idx)
            fwhm_results.append(fwhm)
    
    return fwhm_results