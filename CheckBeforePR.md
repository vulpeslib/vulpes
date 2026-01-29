# Checks Before Pull Requests

Run these checks locally before opening a pull request. Run the commands inside the devcontainer so the environment matches CI.

## Tests
Run from the `build` folder:

```bash
make clean
cmake .. -DCMAKE_BUILD_TYPE=Debug
ctest -j<N_JOBS>
```

## Static analysis
Run the cpplint wrapper from the repository root (`vulpes`):

```bash
./ci/static_analysis/run_cpplint.sh /workspaces/vulpes /workspaces/vulpes/build
```

Also run cppcheck if used by CI:

```bash
./ci/static_analysis/run_cppcheck.sh /workspaces/vulpes /workspaces/vulpes/build
```

## Format checker
Run the formatter checks from the repository root (`vulpes`):

```bash
ci/format_checks/fix_all_files.sh
```

