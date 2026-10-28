#!/bin/bash
# The venv of methods/konfai_app, which runs the KonfAI apps of the three tasks.
exec "$(dirname "$(readlink -f "$0")")/../konfai_app/setup.sh"
