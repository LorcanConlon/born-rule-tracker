#!/bin/bash
# Daily entry point for the scheduler: one `tick` per provider whose environment exists.
# IBM submits on its own budget logic; IQM and Quandela only submit when "enabled": true is set in
# data_iqm/config.json or data_quandela/config.json. A failure in one provider does not stop the others.
cd "$(dirname "$0")"
[ -x .venv/bin/python ]          && { .venv/bin/python kappa_tracker.py tick           || echo "IBM tick failed ($?)"; }
[ -x .venv-iqm/bin/python ]      && { .venv-iqm/bin/python -W ignore kappa_iqm.py tick || echo "IQM tick failed ($?)"; }
[ -x .venv-quandela/bin/python ] && { .venv-quandela/bin/python kappa_quandela.py tick || echo "Quandela tick failed ($?)"; }
for py in .venv .venv-iqm .venv-quandela; do
  [ -x $py/bin/python ] && { $py/bin/python -W ignore combined_plot.py || echo "combined plot failed ($?)"; break; }
done
# The website in docs/ (build_site.py) and the public copy of the results (publish.sh). In a git clone these
# run only on the machine that publishes: turn it on there with `git config kappa.publish true`.
publish="$(git config --get kappa.publish 2>/dev/null)"
if [ ! -d .git ] || [ "$publish" = true ]; then
  for py in .venv .venv-iqm .venv-quandela; do
    [ -x $py/bin/python ] && { $py/bin/python -W ignore build_site.py || echo "site build failed ($?)"; break; }
  done
fi
[ "$publish" = true ] && { ./publish.sh || echo "publish failed ($?)"; }
exit 0
