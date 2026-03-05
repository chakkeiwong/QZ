# AGENTS.md

## Cursor Cloud specific instructions

This is a pure-Python scientific computing library implementing QZ (Generalized Schur) decomposition in TensorFlow. There is no web server, database, Docker, or build system.

### Dependencies

- **Runtime**: `tensorflow`, `numpy`
- **Testing**: `scipy`, `pytest`
- **Linting**: `ruff` (no project-specific config; run with defaults)

All installed via `pip install tensorflow numpy scipy pytest ruff`.

### Running tests

```
pytest test_qz_industrial.py -v -k "not slow"
```

Other test files: `test_qz_simple.py`, `test_qz_comparison.py`, `test_qz_stress.py`. Mark heavy tests with `-k "not slow"` to skip long-running benchmarks.

### Running the tutorial demo

```
python3 -c "from Test_qz_tutorial import SimpleTestQZ; SimpleTestQZ()"
```

### Linting

```
ruff check qz_industrial.py
```

No project-specific lint config exists; ruff runs with defaults.

### Notes

- No GPU is required; TensorFlow runs on CPU. Ignore CUDA-related warnings in output.
- The `$HOME/.local/bin` directory must be on `PATH` for `pytest` and `ruff` CLI commands to work (pip installs to `--user` by default).
- Some test failures are pre-existing in the codebase (e.g. `_ggbal` TypeError from TF nest structure mismatches, convergence warnings on larger matrices). These are not environment issues.
