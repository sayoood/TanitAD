#!/bin/bash
# The label workers' python for navtest: its metric cache was written on Windows and records its own file name as a WindowsPath, which Linux cannot rebuild.
# The record is read as a pure path instead; nothing else changes (control K1 compares every score with the official ones).
# usage: label_py_nt.sh -u worker.py ARGS (as refcv10_labeller calls it)
[ "$1" = -u ] && shift
exec /home/nvidia/venvs/navsim-cpu/bin/python -u -c 'import pathlib, runpy, sys; pathlib.WindowsPath = pathlib.PureWindowsPath; sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")' "$@"
