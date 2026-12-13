#!/usr/bin/env bash
# Quick path: everything that runs from the shipped files alone (no South African data, no weights, no GPU; < 1 min on a
# laptop CPU, < 0.5 GB). Re-derives the files below from shipped inputs and checks they match the shipped copies, then rebuilds
# the paper (HTML, and the PDF if Chrome/Chromium is installed) from results/paper_numbers.json.
# Usage (from the archive root, inside the venv):  bash tools/quick_path.sh [--chrome <path>]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
export NT=${NT:-2} OMP_NUM_THREADS=${NT:-2} MPLBACKEND=Agg
BK=$(mktemp -d)
trap 'rm -rf "$BK"' EXIT
cp results/round1_rules.json figures/fig_interp.png figures/fig_gfw.png "$BK"/

echo "1/5 scripts/21_round1_rules.py (pre-registered round-1 rules, Table A2)"
$PY scripts/21_round1_rules.py > /dev/null
echo "2/5 scripts/32_unseen_adapter.py (Colab unseen-vessel result -> paper fields, Table 2)"
$PY scripts/32_unseen_adapter.py --pooled colab/results/results_pooled.json --out "$BK/unseen_vessel.json" > /dev/null
echo "3/5 scripts/42_fig_interp.py (interpretability figure, not in the PDF)"
$PY scripts/42_fig_interp.py
echo "4/5 scripts/gfw_fig.py (AIS check figure, not in the PDF)"
$PY scripts/gfw_fig.py

$PY - "$BK" <<'EOF'
import hashlib, json, sys
bk = sys.argv[1]; bad = 0
for new, old in (('results/round1_rules.json', f'{bk}/round1_rules.json'), (f'{bk}/unseen_vessel.json', 'results/unseen_vessel.json')):
    same = json.load(open(new)) == json.load(open(old)); bad += not same
    print(f'   {old.split("/")[-1]}: {"identical to the shipped file" if same else "DIFFERS from the shipped file"}')
h = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
for f in ('fig_interp.png', 'fig_gfw.png'):
    print(f'   {f}: ' + ('byte-identical to the shipped figure' if h(f'figures/{f}') == h(f'{bk}/{f}') else
                          'redrawn (bytes differ from the shipped figure; compare by eye: fonts or library build can differ)'))
sys.exit(1 if bad else 0)
EOF

echo "5/5 tools/render_from_numbers.py (paper from results/paper_numbers.json)"
$PY tools/render_from_numbers.py "$@"
echo "quick path done"
