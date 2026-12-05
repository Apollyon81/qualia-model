#!/usr/bin/env python3
"""Launcher that loads qualia_compat before running target script."""
import sys
import os

# Add trainer directory to path
trainer_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, trainer_dir)

# Load qualia_compat FIRST to monkey-patch qualia
import qualia_compat
print("[launcher] qualia_compat loaded, qualia API mocked")

# Now run the target script
if len(sys.argv) < 2:
    print("Usage: python run_with_qualia_compat.py <script.py> [args...]")
    sys.exit(1)

script_path = sys.argv[1]
script_args = sys.argv[2:]

# Update sys.argv for the target script
sys.argv = [script_path] + script_args

# Execute the script
with open(script_path, "r", encoding="utf-8") as f:
    code = compile(f.read(), script_path, 'exec')
    exec(code, {"__name__": "__main__", "__file__": script_path})
