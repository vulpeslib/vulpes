# Developers Setup

1. Install Docker
2. Install VS Code
3. Install the "Docker" and "Remote Container" extension
4. Should be promped to enter the `.devcontaier` when opening the `vulpes` folder


# Workflows
We employ GitHub workflows to check code quality and automate tasks.
If you are interested in testing locally a workflow before pushing it use [Act](https://nektosact.com/installation/index.html).

## Build devcontainer
The workflow `build-publish-docker-image` automatically builds the Docker image of the devcontainer and pushed it to the GitHub regestry of the Vulpes organization each time `.devcontainer/Dockerfile` changes.

## Website deploy
The workflow `build-publish-docs` automatically builds and deploy the documentation of the library to the GitHub page of the organization. The website is built with Doxygen and includes various [additional documentation](https://doxygen.nl/manual/additional.html), such as this page.
