### CONTAINING FUNCTIONS TO PROCESS AND SAVE DATA FROM RAW SIGNALS
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import minimum_filter
from scipy.fft import rfft, irfft, rfftfreq
import fly_heart.extract_signals as sig
import fly_heart.samples_processing as samples
import fly_heart.analysis_across_stages as stage

def 