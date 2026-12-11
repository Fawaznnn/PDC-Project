# Parallel and Distributed Processing of Satellite Images

**Course:** Parallel and Distributed Computing (PDC)
**Student:** Fawaz Khawaja Naseer Tariq (SAP ID: 59028)
**Program:** BS Data Science, Riphah International University

In this project I process **27,000 satellite images** from the EuroSAT dataset and run the same image processing in four different ways, then compare how fast each one is.

| Method | How it works |
|---|---|
| **Serial** | 1 CPU core processes the images one by one |
| **Parallel (multiprocessing)** | The images are split into chunks and shared between 2 CPU cores |
| **Distributed (MPI)** | A manager process sends a part of the data to each process (scatter) and collects the results back (gather) |
| **GPU (PyTorch CUDA)** | Thousands of GPU cores process 500 images at once |

## What happens to every image

Grayscale → enlarge 4x (64x64 to 256x256) → Gaussian blur → Sobel edge detection.
The output for each image is its average edge strength.

![Sample images](images/sample_images.png)

![Processing steps](images/processing_steps.png)

## PDC concepts covered

- Data parallelism
- Processes vs threads (and Python's GIL)
- Speedup and efficiency
- Overhead and granularity (chunk size test)
- Load balancing
- Message passing with MPI (scatter / gather, ranks)
- GPU parallelism
- Amdahl's law
- Correctness check (every method gives the same result as the serial version)

## Files

| File | What it is |
|---|---|
| `PDC_Project_Satellite_Image_Processing.ipynb` | The main notebook. Everything runs from here, including the GUI |
| `image_ops.py` | Image processing code used by the serial, parallel and MPI versions |
| `mpi_edges.py` | The MPI program (scatter, work, gather) |
| `requirements.txt` | Python packages used |
| `images/` | Figures used in this README |

Note: the notebook also creates `image_ops.py` and `mpi_edges.py` itself (with `%%writefile`), so you only need the notebook to run the project.

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com/).
2. Go to **Runtime > Change runtime type > T4 GPU**.
3. Click **Runtime > Run all**.

The notebook installs Open MPI, mpi4py and Gradio, downloads EuroSAT automatically, runs all four methods, makes the charts and starts the GUI.

To run only the MPI part from a terminal:

```bash
mpirun --allow-run-as-root --oversubscribe -np 2 python3 mpi_edges.py 27000
```

## GUI

The Gradio app has two tabs:
- **Speed test:** choose the number of images and the methods, press Run, and see the times, a speedup table and charts.
- **Image steps:** choose a land type and see each processing step.

Gradio gives a public link, so the app can also be opened on a phone while the notebook is running.

## Tools

Python, NumPy, OpenCV, multiprocessing, Open MPI, mpi4py, PyTorch (CUDA), Matplotlib, pandas, Gradio, Google Colab.

## Dataset

EuroSAT: 27,000 RGB images (64x64) from the Sentinel-2 satellite in 10 land-use classes.
P. Helber, B. Bischke, A. Dengel and D. Borth, "EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification," IEEE JSTARS, 2019.
