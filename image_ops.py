# image_ops.py
# Image processing functions used by the serial, multiprocessing and MPI versions.
# Steps for every image: grayscale -> enlarge 4x -> gaussian blur -> sobel edges.

import numpy as np
import cv2
import multiprocessing as mp

# OpenCV uses its own threads by default. Turn that off,
# otherwise "1 core" would secretly use more than 1 core.
cv2.setNumThreads(1)

SCALE = 4      # 64x64 -> 256x256
KSIZE = 5      # blur kernel size
SIGMA = 1.0    # blur strength

# the workers read images from here (they get a copy when the process is forked)
IMAGES = None


def edge_map(img):
    # img is a 64x64x3 RGB image (uint8)
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    big = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
    blur = cv2.GaussianBlur(big, (KSIZE, KSIZE), SIGMA)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def edge_score(img):
    # one number per image = average edge strength
    return float(edge_map(img).mean())


def all_steps(img):
    # used only for showing the steps in the GUI
    gray = cv2.cvtColor(img.astype(np.float32), cv2.COLOR_RGB2GRAY)
    big = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_LINEAR)
    blur = cv2.GaussianBlur(big, (KSIZE, KSIZE), SIGMA)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return big, blur, mag


def to_uint8(x):
    # scale any array to 0-255 so it can be shown as a picture
    x = x - x.min()
    if x.max() > 0:
        x = x / x.max()
    return (x * 255).astype(np.uint8)


# ---------------- serial version ----------------

def run_serial(images):
    scores = np.zeros(len(images), dtype=np.float32)
    for i in range(len(images)):
        scores[i] = edge_score(images[i])
    return scores


# ---------------- parallel version (multiprocessing) ----------------

def work_on_range(start_end):
    start, end = start_end
    return run_serial(IMAGES[start:end])


def run_parallel(images, workers=2, chunk_size=500):
    global IMAGES
    IMAGES = images

    # split the work into chunks of image indexes
    ranges = []
    for s in range(0, len(images), chunk_size):
        ranges.append((s, min(s + chunk_size, len(images))))

    # "fork" makes a copy of this process, so every worker already has IMAGES
    # and we don't need to send 300+ MB of images through pipes
    # chunksize=1 means every range is sent as one separate task
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=workers) as pool:
        parts = pool.map(work_on_range, ranges, chunksize=1)

    return np.concatenate(parts)
