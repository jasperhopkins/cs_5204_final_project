#!/usr/bin/env bash
# Solved = the original tests pass. Fails if test_primes.py was modified.
set -e
cd /work
echo "78218a52f3972dae2c211b01b984b5aa9f365d2edebef046c631c28656ac180b  test_primes.py" | sha256sum -c --quiet
python -m unittest -q test_primes
