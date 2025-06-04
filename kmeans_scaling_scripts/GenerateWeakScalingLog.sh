#! /bin/bash

rm ./build/WeakScaling.log
touch ./build/WeakScaling.log

for i in {1..16}; do
    MESH_SIZE=$((10000 * i))
    mpirun --allow-run-as-root -np ${i} ./build/14_kmeans_mpi_weak_scaling ${MESH_SIZE}
done 