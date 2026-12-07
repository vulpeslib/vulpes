# Checks Before Pull Requests

Run these checks locally before opening a pull request. Run the commands inside the devcontainer so the environment matches CI.

## Tests
Run from the `build` folder:

```bash
make clean
cmake .. -DCMAKE_BUILD_TYPE=Debug
make -j4
ctest -j4
```

Test also with -DCMAKE_BUILD_TYPE=Release mode.

## Static analysis
Run the cpplint wrapper from the repository root (`vulpes`):

```bash
# from repo root
./ci/static_analysis/run_cpplint.sh "$PWD" "$PWD/build"
```

Also run cppcheck if used by CI:

```bash
# from repo root
./ci/static_analysis/run_cppcheck.sh "$PWD" "$PWD/build"
```

## Format checker
Run the formatter checks from the repository root (`vulpes`):

```bash
# from repo root
./ci/format_checks/fix_all_files.sh
```
Optional arguments: `--name "Name Surname"`, `--email "your@email.com"`
