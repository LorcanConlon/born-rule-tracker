#!/bin/bash
# Create the Python environments next to this script. Run again after moving the folder
# (virtual environments cannot be moved).
#
#   ./setup_env.sh              all three: IBM (.venv), IQM (.venv-iqm), Quandela (.venv-quandela)
#   ./setup_env.sh ibm iqm      only the ones named
#
# The three are separate because IQM's client needs an older Qiskit than the IBM runtime uses.
set -euo pipefail
cd "$(dirname "$0")"
[ $# -eq 0 ] && set -- ibm iqm quandela

make_env() {  # make_env <dir> <packages...>
  local dir="$1"; shift
  rm -rf "$dir"
  if command -v uv >/dev/null 2>&1; then
    uv venv "$dir" --python 3.12
    uv pip install --python "$dir/bin/python" "$@"
  else
    python3 -m venv "$dir"
    "$dir/bin/python" -m pip install --upgrade pip
    "$dir/bin/python" -m pip install "$@"
  fi
}

for which in "$@"; do
  case "$which" in
    ibm)      make_env .venv -r requirements.txt qiskit-aer
              .venv/bin/python -c "import qiskit, qiskit_ibm_runtime as r; print('IBM: qiskit', qiskit.__version__, '| qiskit-ibm-runtime', r.__version__)" ;;
    iqm)      make_env .venv-iqm -r requirements-iqm.txt
              .venv-iqm/bin/python -W ignore -c "import qiskit, importlib.metadata as m; print('IQM: qiskit', qiskit.__version__, '| iqm-client', m.version('iqm-client'))" ;;
    quandela) make_env .venv-quandela -r requirements-quandela.txt
              .venv-quandela/bin/python -c "import perceval as p; print('Quandela: perceval', p.__version__)" ;;
    *) echo "unknown environment '$which' (use ibm, iqm, quandela)"; exit 1 ;;
  esac
done
