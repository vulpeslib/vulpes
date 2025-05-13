# Developers Setup

1. Install Docker Desktop [link](https://docs.docker.com/desktop/) and follow the instruction for your OS. To check that the installation is working try to run `sudo docker run hello-world`
2. Manage Docker as a non-root user [link](https://docs.docker.com/engine/install/linux-postinstall/)
3. Install VS Code [link](https://code.visualstudio.com/)
4. Install the "Docker" and "Dev Container" extension in VS Code (Open the extension panel with Ctrl+Shift+X)
5. Should be promped to enter the `.devcontaier` when opening the `vulpes` folder

Every time you install a kernel update you may need to restart your pc to use this setup.

# Use the Docker from VSCode
- To create a new terminal from VS Code use `Ctrl+Shift+P` and select `Terminal: Create New Terminal`
- To enter the docker from a generic terminal, find the name of the container using `docker ps -a`, then use `docker exec -it <docker container name> /bin/bash` to open the container in interactive mode

# Workflows
We employ GitHub workflows to check code quality and automate tasks.
If you are interested in testing locally a workflow before pushing it use [Act](https://nektosact.com/installation/index.html).

## Build devcontainer
The workflow `build-publish-docker-image` automatically builds the Docker image of the devcontainer and pushed it to the GitHub regestry of the Vulpes organization each time `.devcontainer/Dockerfile` changes.

## Website deploy
The workflow `build-publish-docs` automatically builds and deploy the documentation of the library to the GitHub page of the organization. The website is built with Doxygen and includes various [additional documentation](https://doxygen.nl/manual/additional.html), such as this page.
