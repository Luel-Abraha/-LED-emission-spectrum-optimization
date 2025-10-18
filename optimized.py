import cv2
from CSL_2025_Python_codes import read_envi, spim2rgb, XYZ2Lab, spim2XYZ, XYZ2RGB, CIE_light_sources, CIE_xyz_1931
import os
import numpy as np
import matplotlib.pyplot as plt
import random
import glob

# ============================
# Helper functions for data processing
# ============================

def row_mean(cube):
    """Calculate mean across rows (row-wise average)."""
    return cube.mean(axis=0)

def replicate_rows(mean_cube, target_rows):
    """Replicate a 2D (cols x bands) array along rows to match target cube size."""
    cols, bands = mean_cube.shape
    expanded = np.tile(mean_cube[np.newaxis, :, :], (target_rows, 1, 1))
    return expanded

# ============================
# File paths for LED spectra and hyperspectral data
# ============================
LED_light = "/home/gl05584z/internship/csl_lab_project/files/LED_emission_spectra/LED_emission_spectra_expTime_85ms_avg_10_spectra/led5"
header_sample = "/home/gl05584z/internship/csl_lab_project/files/Luel_Abrha/capture/sample_scan_0053"
header_white  = "/home/gl05584z/internship/csl_lab_project/files/Luel_Abrha/capture/WHITEREF_sample_scan_0053"
header_dark   = "/home/gl05584z/internship/csl_lab_project/files/Luel_Abrha/capture/DARKREF_sample_scan_0053"

# ============================
# Load hyperspectral cubes
# ============================
sample_cube, wavelengths = read_envi(header_sample, rawFileExt=".raw")
white_cube, _            = read_envi(header_white,  rawFileExt=".raw")
dark_cube, _             = read_envi(header_dark,   rawFileExt=".raw")

# ============================
# Compute row-wise mean for white and dark references and replicate to match sample
# ============================
white_mean = row_mean(white_cube)
dark_mean  = row_mean(dark_cube)
white_expanded = replicate_rows(white_mean, sample_cube.shape[0])
dark_expanded  = replicate_rows(dark_mean,  sample_cube.shape[0])

# ============================
# Compute reflectance cube and clip values to [0,1]
# ============================
Rsample = (sample_cube - dark_expanded) / (white_expanded - dark_expanded)
Rsample = np.clip(Rsample, 0, 1)
print("Reflectance cube shape:", Rsample.shape)

# ============================
# Crop wavelengths to visible range (400–700 nm)
# ============================
mask = (wavelengths >= 400) & (wavelengths <= 700)
wavelengths_crop = wavelengths[mask]

# ============================
# Function to crop rectangular AOI from reflectance cube
# ============================
def crop_rectangular_aoi(Rsample, x_start, x_end, y_start, y_end):
    return Rsample[y_start:y_end, x_start:x_end, :]

# ============================
# Crop sample cube for main AOI and visible spectrum
# ============================
R_crop = crop_rectangular_aoi(Rsample, x_start=900, x_end=1300, y_start=150, y_end=450)
Rsample_crop = R_crop[:, :, mask]
print("Reflectance cube shape:", Rsample_crop.shape)

# Additional crop for visualization
R_crop1 = crop_rectangular_aoi(Rsample, x_start=750, x_end=1435, y_start=30, y_end=580)

# ============================
# Function to select two spectra (R1, R2) interactively by clicking on RGB image
# ============================
def select_R1_R2(Rsample_crop, wavelengths_crop, lsource='D65'):
    RGB_crop = spim2rgb(Rsample_crop, wavelengths_crop, lsource=lsource, clip_min=0, clip_max=1)

    # Display image and collect two points
    fig, ax = plt.subplots()
    ax.imshow(RGB_crop)
    ax.set_title("Click first spot, then second spot")
    ax.axis("off")
    coords = plt.ginput(2, timeout=0)
    coords = [(int(round(x)), int(round(y))) for (x, y) in coords]
    print("coordinates",coords)

    # Mark the selected points on image
    colors = ['red', 'green']
    labels = ['R1', 'R2']
    ax.imshow(RGB_crop)
    for (x, y), c, l in zip(coords, colors, labels):
        ax.plot(x, y, marker='.', color=c, markersize=10, markeredgewidth=1)
        ax.text(x+10, y-10, f"{l}\n({x},{y})", color=c, fontsize=10)
    plt.show()

    # Extract spectra at selected coordinates
    def extract_spectrum(cube, x, y):
        print(f"Extracting from row={y}, col={x}")
        return cube[y, x, :]

    R1 = extract_spectrum(Rsample_crop, coords[0][0], coords[0][1])
    R2 = extract_spectrum(Rsample_crop, coords[1][0], coords[1][1])
    print("R1",R1)
    print("R2",R2)
    
    return R1, R2, coords

R1, R2, coords = select_R1_R2(Rsample_crop, wavelengths_crop, lsource='D65')

# ============================
# Load LED spectra, interpolate to match sample wavelengths, normalize
# ============================
led_files = sorted(glob.glob("/home/gl05584z/internship/csl_lab_project/files/LED_emission_spectra/LED_emission_spectra_expTime_85ms_avg_10_spectra/led*.txt"))
LLEDs_interp = []
LLEDs_interp2 = []
for f in led_files:
    data = np.loadtxt(f)
    led_wavelengths = data[:, 0]
    led_values = data[:, 1]
    L_interp = np.interp(wavelengths_crop, led_wavelengths, led_values)
    LLEDs_interp.append(L_interp)
    LLEDs_interp2.append(L_interp)

LLEDs_interp = np.array(LLEDs_interp)
LLEDs_interp2 = np.array(LLEDs_interp2)
LLEDs_interp2 /= np.max(LLEDs_interp2)  # normalize each LED to 0–1

# ============================
# Print interpolated LED spectra
# ============================
for wl_idx, wl in enumerate(wavelengths_crop):
    print(f"{wl:.1f}", end='')
    for led_idx in range(LLEDs_interp.shape[0]):
        print(f"\t{LLEDs_interp[led_idx, wl_idx]:.4f}", end='')
    print()

# ============================
# Plot all LED spectra
# ============================
os.makedirs("report_figures", exist_ok=True)
plt.figure(figsize=(10,6))
colors = plt.cm.tab10(np.arange(LLEDs_interp.shape[0]))
for i in range(LLEDs_interp.shape[0]):
    plt.plot(wavelengths_crop, LLEDs_interp[i], '-o', markersize=4, color=colors[i], label=f'LED{i+1}')
plt.xlabel("Wavelength (nm)")
plt.ylabel("Interpolated Intensity")
plt.title("Interpolated Spectra of LEDs")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("report_figures/all_leds_interpolated.png", dpi=200)
plt.show()

# ============================
# Spectrum-based cost function for PSO optimization
# ============================
def cost_function(mu, LLEDs_interp, R1, R2, wavelengths_crop, goal):
    L_opt = np.dot(mu, LLEDs_interp)
    XYZ1 = spim2XYZ(R1[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_opt)[0,0,:]
    XYZ2 = spim2XYZ(R2[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_opt)[0,0,:]
    RGB1 = spim2rgb(R1[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_opt, clip_min=np.nan, clip_max=np.nan)[0,0,:]
    RGB2 = spim2rgb(R2[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_opt, clip_min=np.nan, clip_max=np.nan)[0,0,:]

    if np.any(np.isnan(RGB1)) or np.any(np.isnan(RGB2)):
        return np.inf if goal.startswith("min") else -np.inf

    Lab1 = XYZ2Lab(XYZ1[np.newaxis,np.newaxis,:])[0,0,:]
    Lab2 = XYZ2Lab(XYZ2[np.newaxis,np.newaxis,:])[0,0,:]
    deltaE = np.linalg.norm(Lab1 - Lab2)
    deltaRGB = np.linalg.norm(RGB1 - RGB2)
    Y1, Y2 = max(XYZ1[1], XYZ2[1]), min(XYZ1[1], XYZ2[1])
    michelson = np.abs(Y2 - Y1) / (Y1 + Y2 + 1e-12)

    if goal == 'min_dE' or goal == 'max_dE':
        return deltaE
    elif goal == 'min_dRGB' or goal == 'max_dRGB':
        return deltaRGB
    elif goal == 'min_Michelson' or goal == 'max_Michelson':
        return michelson
    else:
        raise ValueError("Unknown goal")

# ============================
# Cost function for given spectrum (array or standard illuminant name)
# ============================
def cost_for_spectrum(L_spec_or_name, R1, R2, wavelengths_crop, goal):
    XYZ1 = spim2XYZ(R1[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_spec_or_name)[0,0,:]
    XYZ2 = spim2XYZ(R2[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_spec_or_name)[0,0,:]
    RGB1 = spim2rgb(R1[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_spec_or_name, clip_min=np.nan, clip_max=np.nan)[0,0,:]
    RGB2 = spim2rgb(R2[np.newaxis,np.newaxis,:], wavelengths_crop, lsource=L_spec_or_name, clip_min=np.nan, clip_max=np.nan)[0,0,:]
    if np.any(np.isnan(RGB1)) or np.any(np.isnan(RGB2)):
        return np.nan
    Lab1 = XYZ2Lab(XYZ1[np.newaxis,np.newaxis,:])[0,0,:]
    Lab2 = XYZ2Lab(XYZ2[np.newaxis,np.newaxis,:])[0,0,:]
    deltaE = np.linalg.norm(Lab1 - Lab2)
    deltaRGB = np.linalg.norm(RGB1 - RGB2)
    Y1, Y2 = max(XYZ1[1], XYZ2[1]), min(XYZ1[1], XYZ2[1])
    michelson = np.abs(Y2 - Y1) / (Y1 + Y2 + 1e-12)

    if goal in ['min_dE', 'max_dE']:
        return deltaE
    elif goal in ['min_dRGB', 'max_dRGB']:
        return deltaRGB
    elif goal in ['min_Michelson', 'max_Michelson']:
        return michelson
    else:
        raise ValueError("Unknown goal")

# ============================
# Particle Swarm Optimization (PSO) implementation
# ============================
def run_PSO(LLEDs_interp, R1, R2, wavelengths_crop, goal, n_particles=600, n_iter=120, n_leds=0, C0=0.95, C1=2, C2=2):
    # Initialize particles and velocities
    X = np.random.rand(n_particles, n_leds)
    V = np.random.randn(n_particles, n_leds)*0.35

    # Normalize particles
    for i in range(n_particles):
        X[i] = np.maximum(X[i], 0)
        total = np.sum(X[i])
        if total > 0:
            X[i] /= total
        else:
            X[i][:] = 0

    P_best = np.copy(X)
    if goal.startswith('min'):
        C_best = np.full(n_particles, np.inf)
        G_best_cost = +np.inf
        compare = np.less
    else:
        C_best = np.full(n_particles, -np.inf)
        G_best_cost = -np.inf
        compare = np.greater

    # Initialize global best
    for i in range(n_particles):
        c = cost_function(X[i], LLEDs_interp, R1, R2, wavelengths_crop, goal)
        C_best[i] = c
        if compare(c, G_best_cost):
            G_best_cost = c
            G_best = X[i].copy()

    g_best_history = []

    # Iterative PSO updates
    for it in range(n_iter):
        for i in range(n_particles):
            r1, r2 = np.random.rand(), np.random.rand()
            V[i] = C0*V[i] + C1*r1*(P_best[i]-X[i]) + C2*r2*(G_best-X[i])
            X[i] += V[i]
            X[i] = np.maximum(X[i], 0)
            s = np.sum(X[i])
            if s > 0:
                X[i] /= s
            else:
                X[i][:] = 0

            c_i = cost_function(X[i], LLEDs_interp, R1, R2, wavelengths_crop, goal)
            if compare(c_i, C_best[i]):
                C_best[i] = c_i
                P_best[i] = X[i].copy()
            if compare(c_i, G_best_cost):
                G_best_cost = c_i
                G_best = X[i].copy()

        g_best_history.append(G_best_cost)
        if it % 20 == 0 or it == n_iter-1:
            print(f"[{goal}] Iteration {it+1}/{n_iter}, Global Best Cost = {G_best_cost:.6f}")

    return G_best, g_best_history

# ============================
# Run PSO for multiple goals and store results
# ============================
goals = ['min_dE','max_dE','min_dRGB','max_dRGB','min_Michelson','max_Michelson']
results = {}
for g in goals:
    print(f"\nRunning PSO for goal: {g}")
    G_best, history = run_PSO(LLEDs_interp, R1, R2, wavelengths_crop, goal=g)
    results[g] = {'mu': G_best, 'history': history}

# ============================
# Define crop offsets for point mapping between AOIs
# ============================
x_start_Rcrop, y_start_Rcrop = 900, 150
x_start_Rcrop1, y_start_Rcrop1 = 750, 30
dx = x_start_Rcrop - x_start_Rcrop1
dy = y_start_Rcrop - y_start_Rcrop1

# ============================
# Function to draw labeled points on RGB images
# ============================
def draw_points_on_rgb(rgb_image, coords, colors, labels):
    rgbuint8 = np.clip(rgb_image * 255, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(rgbuint8, cv2.COLOR_RGB2BGR)
    for (x, y), color, label in zip(coords, colors, labels):
        bgr_color = tuple(int(c * 255) for c in color[::-1])
        cv2.circle(bgr, (int(x), int(y)), radius=1, color=bgr_color, thickness=-1)
        cv2.putText(bgr, label, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, bgr_color, 2, cv2.LINE_AA)
    return bgr

# ============================
# Post-processing: Generate plots, optimized spectra, and save results
# ============================
summary_lines = []
report_dir = "report_figures"
os.makedirs(report_dir, exist_ok=True)

for g in goals:
    mu = results[g]['mu']
    print(f"Final mu for {g} =", mu)

    # Compute optimized illuminant spectrum
    L_opt = np.dot(mu, LLEDs_interp)
    L_opt2 = np.dot(mu, LLEDs_interp2)

    # Evaluate cost improvements vs standard illuminant D65
    cbest = cost_for_spectrum(L_opt, R1, R2, wavelengths_crop, g)
    cost_D65 = cost_for_spectrum('D65', R1, R2, wavelengths_crop, g)
    improvement = None if np.isnan(cbest) or np.isnan(cost_D65) else cost_D65 - cbest
    summary_lines += [
        f"Goal: {g}",
        f" cbest (optimized): {cbest}",
        f" cost with D65: {cost_D65}",
        f" improvement (D65 -> opt): {improvement}",
        ""
    ]

    # Plot R1/R2 spectra
    plt.figure(figsize=(10, 6))
    plt.plot(wavelengths_crop, R1, '--', label='R1')
    plt.plot(wavelengths_crop, R2, '--', label='R2')
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Magnitude")
    plt.title(f"R1/R2 — {g}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{report_dir}/R1_R2_{g}.png", dpi=200)
    plt.close()

    # Plot optimized LED spectrum
    plt.figure(figsize=(10, 6))
    plt.plot(wavelengths_crop, L_opt, label=f'L_opt ({g})', linewidth=2)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Intensity")
    plt.title(f"Optimized Illuminant {g}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{report_dir}/Lopt_{g}.png", dpi=200)
    plt.close()

    # Save optimized spectrum to text file
    np.savetxt(f"{report_dir}/Lopt_spectrum_{g}.txt", np.column_stack((wavelengths_crop, L_opt)), fmt="%.6f")

    # Generate RGB images under L_opt and D65
    try:
        RGBoptim = spim2rgb(R_crop1[:, :, mask], wavelengths_crop, lsource=L_opt, clip_min=0, clip_max=1)
        RGBD65 = spim2rgb(R_crop1[:, :, mask], wavelengths_crop, lsource='D65', clip_min=0, clip_max=1)
    except Exception as e:
        print(f"Warning: spim2rgb failed for {g}: {e}")
        RGBoptim, RGBD65 = None, None

    # Shift clicked coordinates to match R_crop1
    coords_shifted = [(x + dx, y + dy) for (x, y) in coords[:2]] if 'coords' in locals() else [(220 + dx, 217 + dy), (188 + dx, 174 + dy)]

    # Save RGB images with labeled points
    if RGBoptim is not None:
        img_with_points = draw_points_on_rgb(RGBoptim, coords_shifted, colors=[(0,0,1),(0,0,1)], labels=['x','x'])
        cv2.imwrite(f"{report_dir}/RGB_optim_{g}_with_points.png", img_with_points)
    if RGBD65 is not None:
        img_with_points_D65 = draw_points_on_rgb(RGBD65, coords_shifted, colors=[(1,0,0),(1,0,0)], labels=['x','x'])
        cv2.imwrite(f"{report_dir}/RGB_D65_{g}_with_points.png", img_with_points_D65)

    # Save PSO convergence plot
    plt.figure(figsize=(8,4))
    plt.plot(results[g]['history'], label=f'Global Best ({g})')
    plt.xlabel("Iteration")
    plt.ylabel("Global Best Cost")
    plt.title(f"Convergence ({g})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{report_dir}/convergence_{g}.png", dpi=200)
    plt.close()

    # Save optimized weights (mu)
    np.savetxt(f"{report_dir}/mu_weights_{g}.txt", mu, fmt="%.6f")

# ============================
# Write summary report
# ============================
report_path = f"{report_dir}/summary_report.txt"
with open(report_path, 'w') as fh:
    fh.write("PSO Optimization Summary\n========================\n\n")
    fh.write(f"Selected ROI coords (clicked): {coords}\n\n")
    fh.writelines(line + "\n" for line in summary_lines)

# ============================
# Global plots for all goals
# ============================
plt.figure(figsize=(12, 6))
for g in goals:
    mu = results[g]['mu']
    L_opt = np.dot(mu, LLEDs_interp)
    plt.plot(wavelengths_crop, L_opt, label=g)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Optimized Intensity")
plt.title("Optimized LED Spectra for All Goals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{report_dir}/optimized_spectra_all_goals.png", dpi=200)
plt.close()

plt.figure(figsize=(12, 6))
for g in goals:
    plt.plot(results[g]['history'], label=g)
plt.xlabel("Iteration")
plt.ylabel("Global Best Cost")
plt.title("PSO Convergence for All Goals")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{report_dir}/psoconvergence_all_goals.png", dpi=200)
plt.close()

print("✅ All done. Figures and reports saved to ./report_figures/")
