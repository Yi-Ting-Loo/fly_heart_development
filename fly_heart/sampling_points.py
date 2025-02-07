import numpy as np
from scipy.signal import argrelextrema
from scipy.signal import peak_widths

# simple algorithm to obtain peak and troughs only 
def obtain_peak_trough_indices(signal):
    peak_idx = argrelextrema(signal, np.greater)[0]
    trough_idx = argrelextrema(-signal, np.greater)[0]
    return peak_idx, trough_idx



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