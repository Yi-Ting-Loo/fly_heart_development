### VERSION 2 OF PROCESSING SIGNALS
import numpy as np
import pandas as pd

import fly_heart.testing_image_analysis as test
import fly_heart.extract_signals as sig
import fly_heart.image_analysis as img
import fly_heart.sampling_points as sampling
import fly_heart.samples_processing as samples

def processing_fly_heart_signals_stages(raw_signals_dict,
                                        bg_values_dict,
                                        distances_dict,
                                        background_subtract_window=80,
                                        amplitude_window=20,
                                        amplitude_factor=5):
    """Process signals list in dictionary"""
    all_stages_name = list(raw_signals_dict.keys())
    processed_signals_dict = {}
    for j in range(len(all_stages_name)):
        dist, raw_signals_list = distances_dict[all_stages_name[j]], raw_signals_dict[all_stages_name[j]]
        bg_values_list = bg_values_dict[all_stages_name[j]]
        if len(dist)>0:
            processed_signals = process_fly_heart_signals(raw_signals_list,
                                                          bg_values_list,
                                                          dist,
                                                          background_subtract_window,
                                                          amplitude_window,
                                                          amplitude_factor)
            processed_signals_dict[all_stages_name[j]] = processed_signals
        else:
            processed_signals_dict[all_stages_name[j]] = []
    return processed_signals_dict

def process_fly_heart_signals(signal_list,
                              bg_values_list,
                              distance,
                              background_subtract_window=80,
                              amplitude_window=20,
                              amplitude_factor=5):
    """Process signals in a list"""
    # background subtract from image 
    bg_subtracted_signals = background_subtract_signals_from_image(signal_list, bg_values_list)

    # get minimum value from the signals skip DAPI values
    minimum_values_for_genes = [np.min(bg_subtracted_signals[i]) for i in range(1, len(bg_subtracted_signals))]

    # window background subtract 
    corrected_signals = img.background_subtract_signals(bg_subtracted_signals[1:],
                                                        background_subtract_window)
    # dapi_and_corrected_signals = [signal_list[0]] + corrected_signals
    # print(len(dapi_and_corrected_signals))

    # smooth signals
    smoothed_signals = img.smooth_signals_list(corrected_signals,
                                               distance,
                                               amplitude_window,
                                               amplitude_factor)

    # # dapi normalise
    # norm_signals = img.normalise_signals(smoothed_signals)

    processed_signals = [smoothed_signals[i] + minimum_values_for_genes[i] for i in range(len(smoothed_signals))]

    # make sure above zero
    processed_signals = [np.where(arr < 0, 0, arr) for arr in processed_signals]


    return processed_signals

# FUNCTION TO SAMPLE PEAK AND TROUGHS FROM PROCESSED SIGNALS
def sampling_signals_peaks_dict(processed_signals_dict):
    sampled_values_dict = {}
    indices_sampled_dict = {}
    signals_name = list(processed_signals_dict.keys())
    for j in range(len(signals_name)):
        signal_to_sample = processed_signals_dict[signals_name[j]]
        indices, sampled_values = sampling.sample_values_signals_peaks(signal_to_sample)
        indices_sampled_dict[signals_name[j]], sampled_values_dict[signals_name[j]] = indices, sampled_values
    return sampled_values_dict, indices_sampled_dict

# FUNCTION TO SUBTRACT BACKGROUND OBTAINED FROM IMAGE
def background_subtract_from_image(signal, bg_value):
    subtracted_signal = signal - bg_value
    subtracted_signal[subtracted_signal < 0] = 0
    return subtracted_signal

def background_subtract_signals_from_image(signals, bg_values, DAPI=True):
    if DAPI:
        # subtract everything except for DAPI
        subtracted_list = [signals[0]]
        for i in range(1, len(signals)):
            subtracted_list.append(background_subtract_from_image(signals[i], bg_values[i]))
        return subtracted_list
    else:
        subtracted_list = [background_subtract_from_image(signals[i], bg_values[i]) for i in range(len(signals))]