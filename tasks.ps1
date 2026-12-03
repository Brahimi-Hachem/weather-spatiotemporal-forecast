param([Parameter(Position=0)][ValidateSet("setup","lint","test","download","run","report")][string]$Task = "test")
switch ($Task) {
  "setup" {
    py -3.12 -m venv .venv
    # CUDA build of torch (RTX 50-series needs cu128). Remove --index-url for CPU-only machines.
    .\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python -m pip install -e ".[dev]"
  }
  "lint"     { .\.venv\Scripts\ruff check . }
  "test"     { .\.venv\Scripts\ruff check .; .\.venv\Scripts\python -m pytest }
  "download" { .\.venv\Scripts\python -m wsforecast.download --config configs\default.toml }
  "run"      { .\.venv\Scripts\python -W ignore -m wsforecast.run --config configs\default.toml }
  "report"   { .\.venv\Scripts\python -m wsforecast.report results.json }
}
