# Testing and Coverage

## Developing tests

To minimize the memory footprint during linking each test file is compiled in a single executable.

Test are written using the Google Test library. The serial tests are than registered in the CTest utility of CMake.

We divide among serial and parallel test. The latter need extra infrastructure to handle MPI.

## Running tests

To run all the (serial) Google tests in parallel execute 
```bash
ctest -j
```

Single tests with the Google Test infrastructure are found in the folder `tests`
