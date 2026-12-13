"""Quick path: rebuild the paper from the shipped numbers, without the South African data or the weights.

scripts/04_build_pdf.py computes every {{placeholder}} of paper/source.html from results/ (it needs the challenge data and the
per-window file results/real_windows_G3.parquet) and saves the filled values in results/paper_numbers.json. This tool fills
paper/source.html from that file in the same order, checks that nothing is left unfilled or marked pending, writes
paper/writeup.html and, if Chrome or Chromium is found, prints paper/writeup.pdf the same way as 04_build_pdf.py.
Usage: python tools/render_from_numbers.py [--chrome <path>] [--no-pdf]
"""
import argparse, json, os, re, shutil, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument('--numbers', default='results/paper_numbers.json'); ap.add_argument('--source', default='paper/source.html')
ap.add_argument('--html', default='paper/writeup.html'); ap.add_argument('--pdf', default='paper/writeup.pdf')
ap.add_argument('--chrome', default=None, help='Chrome/Chromium binary (default: look in the usual places)')
ap.add_argument('--no-pdf', action='store_true')
a = ap.parse_args()

V = json.load(open(a.numbers))
html = open(a.source).read()
need = set(re.findall(r'\{\{(\w+)\}\}', html))
for k, v in V.items():
    html = html.replace('{{' + k + '}}', v)
left = re.findall(r'\{\{(\w+)\}\}', html)
if left: sys.exit(f'unfilled placeholders (paper_numbers.json is older than source.html? re-run scripts/04_build_pdf.py): {left}')
if 'class="pending"' in html: sys.exit('paper_numbers.json comes from a --draft build (pending marks); not rendering')
open(a.html, 'w').write(html)
print(f'filled {len(need)} placeholders from {a.numbers} -> {a.html}')
if a.no_pdf: sys.exit(0)
cands = [a.chrome] if a.chrome else ['/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
                                      '/Applications/Chromium.app/Contents/MacOS/Chromium', 'google-chrome', 'google-chrome-stable',
                                      'chromium', 'chromium-browser', 'chrome']
chrome = next((c for c in cands if c and (os.path.exists(c) or shutil.which(c))), None)
if chrome is None:
    print('no Chrome/Chromium found: HTML written, PDF skipped (pass --chrome <path>)'); sys.exit(0)
out = os.path.abspath(a.pdf)
subprocess.run([chrome, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={out}',
                'file://' + os.path.abspath(a.html)], check=True, capture_output=True)
print('wrote', out)
