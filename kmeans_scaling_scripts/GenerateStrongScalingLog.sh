#! /bin/bash

rm ./build/StrongScaling.log
touch ./build/StrongScaling.log

for i in {1..16}; do
    mpirun --allow-run-as-root -np ${i} ./build/13_kmeans_mpi_strong_scaling
done 