# Local Install & Build - Docker


* Install [Docker Desktop](https://docs.docker.com/desktop/) (Windows/macOS) or [Docker Engine](https://docs.docker.com/engine/install/) (Linux), following the instructions for your OS. Verify the installation with `docker run hello-world`.
* On Linux, configure [Docker as a non-root user](https://docs.docker.com/engine/install/linux-postinstall/) if needed.
* Install [VS Code](https://code.visualstudio.com/).
* Clone the repository: `git clone https://github.com/vulpeslib/vulpes.git --recursive`.
  - **NOTE:** On Windows with WSL, cloning inside the WSL filesystem (e.g., `~/vulpes`) is generally faster than cloning under `/mnt/c/`.

* Open the repository in VS Code.
* Install the **Dev Containers** extension in VS Code (open the Extensions panel with `Ctrl+Shift+X`). The Docker extension is optional.
* VS Code should prompt you to reopen the project in a development container. If not, use `Ctrl+Shift+P` → **Dev Containers: Reopen in Container**. On the first launch, VS Code will build the Docker image automatically. This may take several minutes.


**Compiler note:** GCC 14 is the tested and recommended compiler for Vulpes. GCC 15 can produce suspected false-positive `-Warray-bounds` warnings in Eigen during Release builds. The devcontainer selects GCC 14; for other environments, set `CC` to `gcc-14` and `CXX` to `g++-14` before configuring CMake. An existing CMake build directory may need to be reconfigured from scratch to select a different compiler. For Open MPI compiler wrappers, set `OMPI_CC=gcc-14` and `OMPI_CXX=g++-14`.

**Warning** Every time you install a kernel update you may need to restart your pc to use this setup.

### MacOS users with M1/M2 chips

If AMD64 emulation is needed, create a machine-specific configuration ignored by Git.
From the repository root, create the local configuration directory:

```bash
mkdir -p .devcontainer/local
```

Create `.devcontainer/local/devcontainer.json` with the following content:

```json
{
  "name": "Vulpes Environment (macOS)",
  "build": {
    "dockerfile": "../Dockerfile",
    "target": "dev",
    "options": ["--platform=linux/amd64"]
  },
  "runArgs": ["--platform=linux/amd64"],
  "customizations": {
    "vscode": {
      "extensions": [
        "ms-vscode.cpptools",
        "ms-vscode.cpptools-extension-pack",
        "ms-vscode.cpptools-themes",
        "ms-vscode.cmake-tools",
        "cheshirekow.cmake-format",
        "foxundermoon.shell-format"
      ]
    }
  },
  "remoteUser": "ubuntu"
}
```

**Build Image** Open VSCode, select "Reopen in Container", and select the local devcontainer configuration.

Proceed with the instructions in the main documentation to complete the setup and start using Vulpes.

## VSCode extensions

Relevant VSCode extensions in the remote container should be automatically installed.

In settings (File > Preferences > Settings) search `C_Cpp.clang_format_style` and set `file` so the C/C++ extension discovers the repository's `.clang-format` automatically. Then you can format with Ctrl+Shift+I.


## Use the Docker from VSCode
- To create a new terminal from VS Code use `Ctrl+Shift+P` and select `Terminal: Create New Terminal`
- To enter the docker from a generic terminal, find the name of the container using `docker ps -a` (the image name should be something similar to `vsc-vulpes-<hash>`), then use `docker exec -it <docker container name> /bin/bash` to open the container in interactive mode

## Simple firsts steps

If you want to jump directly into the code, run from the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

To test the code
```bash
ctest --test-dir build -j2 --output-on-failure
```

To check the failure of a test, you can run the single executable in the `tests` folder.

# Installation of Vulpes on Cluster - Apptainer Image

## 1. Install Vulpes on cluster
Clone the library from github and install all the third party libraries.
```bash
git clone git@github.com:vulpeslib/vulpes.git --recursive
cd vulpes
```
## 2. Setup Apptainer on cluster:
You need to have apptainer installed on your HPC system
```bash
# Check version to confirm installation
apptainer --version
```
If Apptainer is unavailable, consult your cluster's documentation or the [official Apptainer installation guide](https://apptainer.org/docs/admin/main/installation.html).

## 3. Build the image
From the repository root:
```bash
apptainer build .apptainer/vulpes_apptainer.sif .apptainer/vulpes.def
```
This creates `.apptainer/vulpes_apptainer.sif`, which can be used on compatible systems with Apptainer installed.

## 4. Run the image and compile Vulpes
Start the container from the repository root:
```bash
apptainer exec .apptainer/vulpes_apptainer.sif bash
```
then the terminal should transform into an Apptainer terminal. 

From the repository root inside the container, start the compilation (see the [Vulpes Documentation](https://vulpeslib.github.io/md__2____w_2vulpes_2vulpes_2doc_2developers-guide_2developer-setup_2index.html)):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```
Test the installation:
```bash
ctest --test-dir build -j2 --output-on-failure
```
