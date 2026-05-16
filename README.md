# Drone Human Detection & Counting System 

This project implements an end-to-end computer vision pipeline tailored for aerial imagery. Using YOLO26s, the system processes high-altitude drone shots to accurately detect cars and people, count total human instances, and monitor model performance via automated evaluation dashboards.

# Project Architecture
The codebase is modularized,

- **Data_visualization.ipynb:** Handles downloading, structuring, and re-indexing the raw VisDrone dataset labels into our target classes.

- **train.py:** Handles training configurations utilizing the state-of-the-art YOLO26s framework.

- **count.py:** Contain main logical scripts that ingest single target assets, compute class frequencies, and run native desktop window rendering loops.

- **Evaluation.py:** Extracts operational records from local database frames to render performance metric dashboards.

# Quick Start Guide
1. Setup Environment
This project was built and tested locally on Linux Mint (Debian base), should work on any debian based distro. Ensure your environment is isolated using a virtual environment:

# Clone the repository and navigate inside
```
# Bash
cd ANTS
```


# Initialize and activate the virtual environment
```
python3 -m venv .venv
source .venv/bin/activate
```
# Install all necessary dependencies
```pip install -r requirements.txt```

2. Run Inference & Visualization
To quickly test the model on a random evaluation frame from the test split, run:

```
#Bash
python count.py
```
