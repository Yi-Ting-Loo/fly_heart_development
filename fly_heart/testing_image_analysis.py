import inspect
import numpy as np
import matplotlib.cm as cm
import fly_heart.image_analysis as img

def fit_linear_line(x, data):
    # Reshape x to a 2D array as required by np.linalg.lstsq
    x_reshaped = x[:, np.newaxis]
    # Solve for the slope using np.linalg.lstsq, with intercept fixed to 0
    slope, _, _, _ = np.linalg.lstsq(x_reshaped, data, rcond=None)
    slope = slope[0]
    predicted = slope*x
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