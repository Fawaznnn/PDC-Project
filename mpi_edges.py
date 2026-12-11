# mpi_edges.py
# Distributed version using MPI.
# Rank 0 is the manager: it splits the images and sends one part to every worker (scatter).
# Every rank processes its own part with its own memory.
# Then all the results are sent back to rank 0 (gather).
#
# run with:  mpirun --allow-run-as-root --oversubscribe -np 2 python mpi_edges.py 27000

import sys
import json
import numpy as np
from mpi4py import MPI
import image_ops

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

n_images = int(sys.argv[1]) if len(sys.argv) > 1 else 27000

if rank == 0:
    images = np.load("eurosat_images.npy")[:n_images]
    start = MPI.Wtime()
    parts = np.array_split(images, size)   # one part for each process
else:
    parts = None

# send the parts (manager -> workers)
my_part = comm.scatter(parts, root=0)

# every process works on its own part
t0 = MPI.Wtime()
my_scores = image_ops.run_serial(my_part)
my_time = MPI.Wtime() - t0

# send the results back (workers -> manager)
all_scores = comm.gather(my_scores, root=0)
all_info = comm.gather({"rank": rank, "images": len(my_part), "compute_time": my_time}, root=0)

if rank == 0:
    total_time = MPI.Wtime() - start
    scores = np.concatenate(all_scores)
    np.save("mpi_scores.npy", scores)

    slowest = max(d["compute_time"] for d in all_info)
    result = {
        "processes": size,
        "images": int(len(scores)),
        "total_time": total_time,
        "communication_time": max(total_time - slowest, 0.0),
        "workers": all_info,
    }
    with open("mpi_result.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"MPI with {size} processes, {len(scores)} images")
    for d in all_info:
        print(f"  rank {d['rank']}: {d['images']} images in {d['compute_time']:.2f} s")
    print(f"  total time (send + work + receive): {total_time:.2f} s")
    print(f"  communication time: {result['communication_time']:.2f} s")
