# MPI Scaling Results with 8 Cores
-> Volevo creare una successione di mesh piu lungas ma l'oggetto mesher quando ho molti punti da errori

| Mesh Size (cells) | Primo test (ms) | MPI-reduce (ms) | MPI-bcast (ms) | Total (ms) |
|------------------|-----------------|-----------------|----------------|------------|
| 100              | 40.206         | 1.049          | 0.063         | 41.318     |
| 200              | 41.761         | 1.141          | 0.084         | 42.986     |
| 400              | 46.993         | 1.793          | 0.113         | 48.899     |
| 800              | 54.461         | 2.561          | 0.142         | 57.164     |
| 1600             | 72.152         | 4.305          | 0.184         | 76.641     |


# MPI Scaling Results for 10,000 cells

| Processors | Primo test (ms) | MPI-reduce (ms) | MPI-bcast (ms) | Total (ms) |
|------------|----------------|-----------------|----------------|------------|
| 1          | 1392.626      | 0.125          | 0.085         | 1392.836   |
| 2          | 718.260       | 11.963         | 0.111         | 730.334    |
| 4          | 394.186       | 16.497         | 0.100         | 410.783    |
| 8          | 231.794       | 16.642         | 0.208         | 248.644    |
| 16         | 174.465       | 23.706         | 0.182         | 198.353    |

From this table we can compute

# Speed up and Efficiency 
Speed up is definied as S=(Tsequential/Tparallelized)
Efficiency is the speedup diveded by the number of cores


| Processors | Primo test (ms) | Speedup | Efficiency |
|------------|-----------------|---------|------------|
| 1          | 1392.626        | 1.00    | 1.00       |
| 2          | 718.260         | 1.94    | 0.97       |
| 4          | 394.186         | 3.53    | 0.88       |
| 8          | 231.794         | 6.01    | 0.75       |
| 16         | 174.465         | 7.98    | 0.50       |

