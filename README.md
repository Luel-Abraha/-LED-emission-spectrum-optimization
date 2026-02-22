# LED Spectral Illumination Optimization for Hyperspectral Imaging using PSO(particle swarm Optimization)

This project implements a computational framework to optimize spectral illumination using Particle Swarm Optimization (PSO) for hyperspectral imaging applications. The goal is to design optimal LED illumination spectra that maximize or minimize perceptual and radiometric contrast between selected regions of interest.

## 🔬 Overview
Hyperspectral imaging systems often rely on fixed illumination sources (e.g., D65), which are not optimal for discriminating specific materials or pigments. This project proposes a data-driven method to optimize illumination spectra by combining multiple LEDs and solving a constrained optimization problem.

The pipeline includes:
- Hyperspectral reflectance calibration using white/dark references  
- Interactive spectral sampling from hyperspectral cubes  
- LED spectral interpolation and normalization  
- PSO-based illumination spectrum optimization  
- Colorimetric and radiometric evaluation (ΔE, ΔRGB, Michelson contrast)  
- Visualization and report generation  

## 🧪 Experimental Setup
- Illumination: Tunable LED light source  
- Data: ENVI hyperspectral cubes with white/dark reference calibration  

## ⚙️ Methodology
1. Load hyperspectral data and perform reflectance calibration  
2. Crop regions of interest and select spectral samples interactively  
3. Interpolate LED emission spectra to sensor wavelengths  
4. Formulate optimization objective (ΔE, ΔRGB, Michelson contrast)  
5. Optimize LED weights using Particle Swarm Optimization  
6. Evaluate against standard illuminant (D65)  
7. Generate plots and reports  

## 📊 Optimization Objectives
- Minimize / maximize color difference (ΔE in CIELab)  
- Minimize / maximize RGB difference  
- Minimize / maximize Michelson luminance contrast  

## 🖼️ Outputs
- Optimized LED spectra  
- PSO convergence plots  
- RGB visualizations under optimized and D65 illumination  
- Summary reports and weight coefficients  

## 🧠 Technologies Used
- Python, NumPy, OpenCV, Matplotlib  
- Hyperspectral imaging (ENVI format)  
- Color science (CIE XYZ, Lab)  
- Particle Swarm Optimization  
- Computational imaging  

## ▶️ How to Run
```bash
python illumination_optimization.py
