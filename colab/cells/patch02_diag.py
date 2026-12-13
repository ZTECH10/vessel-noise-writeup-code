# Patch cell B (9 Dec) - split each finished fold model's val_B2 error into trained-clip vs unheard-clip windows (~1 min per fold).
import os, sys, json, subprocess
BASE = '/content/vessel_unseen'; KIT = f'{BASE}/kit'; OUT = f'{BASE}/out'
for k in (0, 1, 2, 3):
    m = f'{OUT}/runs/F{k}/model.pt'
    if os.path.exists(m) and not os.path.exists(f'{OUT}/diag_f{k}.json'):
        subprocess.run([sys.executable, f'{KIT}/diag_valb2.py', '--fold', str(k), '--model', m, '--out', f'{OUT}/diag_f{k}.json'],
                       check=True, stdout=subprocess.DEVNULL)
    if os.path.exists(f'{OUT}/diag_f{k}.json'):
        d = json.load(open(f'{OUT}/diag_f{k}.json'))
        print(f'fold {k}: windows trained-only {d["frac_windows"]["trained_only"]:.2f} | RMSE fp32 all {d["fp32"]["all"]:.4f}, '
              f'trained-only {d["fp32"]["trained_only"]:.4f}, unheard vessel {d["fp32"]["unheard_vessel_c"]:.4f}, '
              f'unheard clip {d["fp32"]["unheard_clip_b"]:.4f} | autocast all {d["autocast"]["all"]:.4f} '
              f'(max diff {d["max_abs_diff_fp32_vs_autocast"]:.4f}) | val_B2.npz {d["val_B2_npz_first8192_fp32"]:.4f}')
