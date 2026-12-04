# Install & Build 

* Install Docker Desktop [link](https://docs.docker.com/desktop/) and follow the instruction for your OS. To check that the installation is working try to run `sudo docker run hello-world`
* Manage Docker as a non-root user [link](https://docs.docker.com/engine/install/linux-postinstall/)
**NOTE:** if you are on Windows this means opening the terminal with Admin privileges (with right click)
* Install VS Code [link](https://code.visualstudio.com/)
* Clone the repository `git clone git@github.com:vulpeslib/vulpes.git --recursive` 
**NOTE:** if you are on Windows, **it is much faster to clone in a folder that is owned by the WSL**. That is, opening the terminal on WSL and cloning in a directory that is **NOT** under `/mnt`
* Open the repository in VSCode
* Install the "Docker" and "Dev Container" extension in VS Code (Open the extension panel with Ctrl+Shift+X)
* Should be promped to enter the `.devcontaier` when opening the `vulpes` folder. We you agree the first time VSCode will start building the Docker container automatically. It will take a few minutes.

**Compiler note:** GCC 14 is the tested and recommended compiler for Vulpes. GCC 15 can produce suspected false-positive `-Warray-bounds` warnings in Eigen during Release builds. The devcontainer selects GCC 14; for other environments, set `CC` to `gcc-14` and `CXX` to `g++-14` before configuring CMake. An existing CMake build directory may need to be reconfigured from scratch to select a different compiler. For Open MPI compiler wrappers, set `OMPI_CC=gcc-14` and `OMPI_CXX=g++-14`.

Every time you install a kernel update you may need to restart your pc to use this setup.

### MacOS users with M1/M2 chips

Move inside the directory and open the `devcontainer.json` file located under the hidden `.devcontainer` folder. 
Substitute the content of the file with the following:
   ``` json
   // For format details, see https://aka.ms/devcontainer.json. For config options, see the
    // README at: https://github.com/devcontainers/templates/tree/main/src/cpp
    {
    "name": "Vulpes Environment",
    "build": {
        "dockerfile": "Dockerfile",
        "options": ["--platform=linux/amd64"]
    },
    "runArgs": ["--platform=linux/amd64"],
    "customizations": {
        "vscode": {
        "extensions": [
            "ms-vscode.cpptools",
            "ms-vscode.cpptools-extension-pack",
            "ms-vscode.cpptools-themes",
            "twxs.cmake",
            "ms-vscode.cmake-tools",
            "cheshirekow.cmake-format",
            "foxundermoon.shell-format"
        ]
        }
    }

    // Features to add to the dev container. More info: https://containers.dev/features.
    // "features": {},

    // Use 'forwardPorts' to make a list of ports inside the container available locally.
    // "forwardPorts": [],

    // Use 'postCreateCommand' to run commands after the container is created.
    // "postCreateCommand": "gcc -v",

    // Configure tool-specific properties.
    // "customizations": {},

    // Uncomment to connect as root instead. More info: https://aka.ms/dev-containers-non-root.
    // "remoteUser": "root"
    }
```
Save and close the file.

**Build Image** Open VScode and select the option "Reopen in container".

Proceed with the instructions in the main documentation to complete the setup and start using Vulpes.
## VSCode extensions

Relevant VSCode extensions in the remote container should be automatically installed.

In settings (File > Preferences > Settings) search "Clang_format_style" and set `file:/workspaces/vulpes/.clang-format`. Then you can format with Ctrl+Shift+I.


## Use the Docker from VSCode
- To create a new terminal from VS Code use `Ctrl+Shift+P` and select `Terminal: Create New Terminal`
- To enter the docker from a generic terminal, find the name of the container using `docker ps -a` (the image name should be something similar to `vsc-vulpes-<hash>`), then use `docker exec -it <docker container name> /bin/bash` to open the container in interactive mode

## Simple firsts steps

If you want to jump directly into the code your first step can be something like

```bash
mkdir build
cmake .. -DCMAKE_BUILD_TYPE=<Release>
make -j<n_jobs>
```

To test the code
```bash
ctest -j<n_jobs>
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
cd .apptainer/
apptainer build vulpes_apptainer.sif vulpes.def
```
This creates `vulpes_apptainer.sif`, which can be used on any cluster with Apptainer/Singularity installed.

## 4. Run the image and compile Vulpes
Start the container:
```bash
# Inside .apptainer/
apptainer exec vulpes_apptainer.sif bash
```
then the terminal should transform into an Apptainer terminal. 

Navigate to the root directory of Vulpes and start the compilation (see the [Vulpes Documentation](https://vulpeslib.github.io/md__2____w_2vulpes_2vulpes_2doc_2developers-guide_2developer-setup_2index.html)):

```bash
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j2
```
Test the installation:
```bash
ctest -j2 --output-on-failure
```
