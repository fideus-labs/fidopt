#!/bin/bash
# The venv of konfai_app, which runs the KonfAI apps of every task.
exec "$(dirname "$(readlink -f "$0")")/../konfai_app/setup.sh"
