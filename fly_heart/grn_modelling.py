from scipy.integrate import solve_ivp
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.patches
from scipy.optimize import fsolve
from collections import Counter
LOKY_MAX_CPU_COUNT = 1
OMP_NUM_THREADS = 1

# Define the systems of ODEs for simulation
def inhibiting_ode(vars, alpha_x, alpha_y, beta_x, beta_y, n):
    x, y = vars
    dx = alpha_x / (1 + y**n) - beta_x * x
    dy = alpha_y / (1 + x**n) - beta_y * y
    return [dx, dy]

def gene_network_ode_inhibiting(t, vars, alpha_x, alpha_y, beta_x, beta_y, n):
    dxdy = inhibiting_ode(vars, alpha_x, alpha_y, beta_x, beta_y, n)
    return dxdy

def activating_ode(vars, alpha_x, alpha_y, beta_x, beta_y, n):
    x, y = vars
    dx = (alpha_x * y**n) / (1 + y**n) - beta_x * x
    dy = (alpha_y * x**n) / (1 + x**n) - beta_y * y 
    return [dx, dy]

def gene_network_ode_activating(t, vars, alpha_x, alpha_y, beta_x, beta_y, n):
    dxdy = activating_ode(vars, alpha_x, alpha_y, beta_x, beta_y, n)
    return dxdy 

# Inspect fixed points
def obtain_fixed_points(gene_network, param_set, initial_guesses):
    fixed_points = [fsolve(gene_network, guess, args=param_set) for guess in initial_guesses]
    unique_fixed_points = np.unique(np.round(fixed_points, decimals=5), axis=0)
    return unique_fixed_points

# stochastic model
def simulate_stochastic_gene_network(gene_network, 
                                     initial_points, 
                                     param_set, 
                                     sigma, 
                                     dt, 
                                     T):
    num_steps = int(T/dt)
    t_values = np.linspace(0, T, num_steps)
    num_trajectories = np.shape(initial_points)[0]
    trajectories = np.zeros((num_trajectories, num_steps+1, 2))

    for i, (x0, y0) in enumerate(initial_points):
        x, y = x0, y0
        traj = [(x, y)]
    
        for _ in range(num_steps):
            dxdy = gene_network(0, (x, y), *param_set)
            dx = dxdy[0]*dt + sigma * np.random.randn() * np.sqrt(dt)
            dy = dxdy[1]*dt + sigma * np.random.randn() * np.sqrt(dt)
            x, y = max(0, x + dx), max(0, y + dy)  # Ensure non-negative values
            traj.append((x, y))
    
        trajectories[i] = traj

    return t_values, trajectories    

# clustering points
def cluster_2d_points(points, n_clusters):
    """
    Clusters a set of 2D points into n groups using K-means.
    
    Parameters:
        points (array-like): A list or NumPy array of shape (N, 2) representing N 2D points.
        n_clusters (int): The number of clusters to form.
        
    Returns:
        labels (np.array): Cluster labels assigned to each point.
        centroids (np.array): Coordinates of cluster centers.
    """
    points = np.array(points)  # Ensure input is a NumPy array
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(points)
    
    labels = kmeans.labels_  # Cluster labels for each point
    centroids = kmeans.cluster_centers_  # Cluster centroids
    cluster_counts = dict(Counter(labels)) # save into a dictionary
    return labels, centroids, cluster_counts

# plotting functions
def adding_transparency(streamplot, axes, alpha):
    streamplot.lines.set_alpha(alpha)
    for art in axes.get_children():
        # we are only interested in FancyArrowPatches
        if not isinstance(art, matplotlib.patches.FancyArrowPatch):
            continue
        art.set_alpha(alpha)

