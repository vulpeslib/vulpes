# Developers Setup

1. Install Docker
2. Install VS Code
3. Install the "Docker" and "Remote Container" extension
4. Should be promped to ender the `.devcontaier` when opening the `vulpes` folder


# Documentation

Run doxygen
```
sed "s/@VULPES_BASE@/\/workspaces\/vulpes/g; s/@VULPES_VERSION@/0.0.1/g; s/@DOXY_OUT@/\/workspaces\/vulpes\/doc/g" < Doxyfile | doxygen -
```

# Test Workflows
Install [Act](https://nektosact.com/installation/index.html)
