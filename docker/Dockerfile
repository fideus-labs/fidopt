# syntax=docker/dockerfile:1
# fidfab:fidopt, the sandbox image of this repository's Fabro runs: fidfab's own (fidfab/docker/Dockerfile) with the
# environment pixi.lock holds already installed. docker/build.sh builds both. Nothing secret is in either.
ARG BASE_IMAGE=fidfab:fidopt-base
FROM ${BASE_IMAGE}

# Installed at /workspace, where Fabro puts a run's checkout: pixi keeps an environment under the path of its workspace,
# so a run finds this one as its own. fidopt itself is editable: its packages need only exist here, a run brings its
# own, and a change to the code does not install everything again.
COPY pyproject.toml pixi.lock README.md LICENSE /workspace/
RUN mkdir -p fidopt/evaluation \
    && touch fidopt/__init__.py fidopt/evaluation/__init__.py \
    && pixi install --frozen \
    && find /workspace -mindepth 1 -delete
