The tests in /work fail. Run them with `cd /work && python -m unittest -v`, find the bugs in
primes.py, and fix them without changing test_primes.py. Make sure all tests pass before you submit.

Notes on this environment:
- There is no interactive editor (no vim, nano, or sudo). Do not try to open one.
- To change a file, print it with `cat`, then rewrite the whole file with a heredoc:
  `cat <<'EOF' > /work/primes.py` ... `EOF`. Avoid multi-line `sed` edits; they easily break indentation.
