# Contributing

Contributions that improve portability, reproducibility, documentation, and
test coverage are welcome.

## Development Setup

1. Create and activate a Python 3.11 virtual environment.
2. Install the appropriate PyTorch build described in `README.md`.
3. Install the project:

   ```bash
   python -m pip install -r requirements.txt
   python -m pip install -e . --no-deps
   ```

4. Run the test suite:

   ```bash
   python -m pytest
   ```

## Pull Requests

- Keep changes focused and explain their effect on reproducibility.
- Add or update tests for behavior changes.
- Do not commit CEBSDB data, model checkpoints, caches, or generated outputs.
- Preserve the fixed historical protocol unless a new protocol is clearly
  labeled and stored in a separate configuration file.
- Report numerical changes to reconstruction or HRV metrics.

## Issues

When reporting a problem, include the operating system, Python version, PyTorch
version, selected device, command used, and the output from:

```bash
python -m scg_to_ecg doctor
```

