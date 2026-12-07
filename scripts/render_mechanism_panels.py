"""Export the mechanism figures' panels as INDIVIDUAL native-resolution images
for LaTeX-side grid layout (same pipeline as render_mechanism_final.py: final
iterates, same scene/crop/seed). Writes
figures/mpanels_<mode>_<scene>/{col}_{dolp,aolp}.png and prints
per-method sRMSE / DoLP PSNR / AoLP error for the LaTeX annotations.

  python scripts/render_mechanism_panels.py --mode phase    --scene .../0061.npy --y0 0 --x0 1000
  python scripts/render_mechanism_panels.py --mode coupling --scene .../0056.npy --x0 1200
"""
import sys, os, argparse
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import pol_batched as PB, datagen as DG, metrics_pol as M
import core.spdata as SP
from core.unrolled_big import BigUnrolledQPR

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "figures")
CK = {"lowdim": "results/sp_lowdim_coupled/final.pt",
      "random": "results/sp_random_coupled/final.pt",
      "decouple": "results/sp_decouple_sensing/final.pt"}


def load(ck, dev):
    net = BigUnrolledQPR(T=8, base=64, unet_depth=3, kinit=40).to(dev)
    net.load_state_dict(torch.load(ck, map_location=dev)); net.eval(); return net


def axis_analyzers(B, L, dev):
    a = torch.zeros(B, L, 2, dtype=torch.complex64, device=dev)
    half = max(1, L // 2); a[:, :half, 0] = 1.0; a[:, half:, 1] = 1.0
    return a


def jones(patch, dev, seed, phase):
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = SP.stokes_to_jones(patch, gen=gen, phase_mode=phase).unsqueeze(0)
    c = patch.shape[0]
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-8).view(-1, 1, 1, 1) * c


def measure(x, L, dev, seed, coupled, decouple=False):
    c = x.shape[1]
    if decouple:
        d = DG.make_masks(1, L, c, dev, seed=seed * 7 + 1, coupled=False); a = axis_analyzers(1, L, dev)
    else:
        d = DG.make_masks(1, L, c, dev, seed=seed * 7 + 1, coupled=coupled)
        a = DG.make_analyzers(1, L, dev, seed=seed * 7 + 2)
    gn = torch.Generator(device=dev).manual_seed(seed * 7 + 3)
    b = DG.add_noise(PB.measure(x, d, a), 0.05, "gaussian", gn)
    return d, a, b


def save_panels(outdir, tag, xx):
    with torch.no_grad():
        D = M.dolp(xx)[0].detach().cpu().numpy()
        A = M.aolp(xx)[0].detach().cpu().numpy()
    plt.imsave(os.path.join(outdir, f"{tag}_dolp.png"), np.clip(D, 0, 1),
               cmap="viridis", vmin=0, vmax=1)
    plt.imsave(os.path.join(outdir, f"{tag}_aolp.png"), A,
               cmap="twilight", vmin=-np.pi / 2, vmax=np.pi / 2)
    print(f"[mpanels] wrote {outdir}/{tag}_{{dolp,aolp}}.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["phase", "coupling"])
    ap.add_argument("--scene", required=True); ap.add_argument("--sp_channel", type=int, default=1)
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--y0", type=int, default=0); ap.add_argument("--x0", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()
    torch.set_default_dtype(torch.float32); dev = "cuda" if torch.cuda.is_available() else "cpu"
    S = SP._load_stokes(args.scene, args.sp_channel); c = args.crop
    patch = torch.tensor(S[args.y0:args.y0 + c, args.x0:args.x0 + c], device=dev, dtype=torch.float32)
    scene_id = os.path.splitext(os.path.basename(args.scene))[0]
    outdir = os.path.join(FIGDIR, f"mpanels_{args.mode}_{scene_id}")
    os.makedirs(outdir, exist_ok=True)

    if args.mode == "phase":
        x_s = jones(patch, dev, args.seed, "lowdim"); x_r = jones(patch, dev, args.seed, "random")
        d, a, b = measure(x_s, args.L, dev, args.seed, coupled=True)
        with torch.no_grad():
            rec_s = load(CK["lowdim"], dev)(d, a, b)
        d2, a2, b2 = measure(x_r, args.L, dev, args.seed, coupled=True)
        with torch.no_grad():
            rec_r = load(CK["random"], dev)(d2, a2, b2)
        cols = [("gt", x_s, x_s, "Ground truth"), ("structured", rec_s, x_s, "structured phase"),
                ("random", rec_r, x_r, "random phase")]
    else:
        x = jones(patch, dev, args.seed, "lowdim")
        d, a, b = measure(x, args.L, dev, args.seed, coupled=True)
        with torch.no_grad():
            rec_c = load(CK["lowdim"], dev)(d, a, b)
        d2, a2, b2 = measure(x, args.L, dev, args.seed, coupled=False, decouple=True)
        with torch.no_grad():
            rec_d = load(CK["decouple"], dev)(d2, a2, b2)
        cols = [("gt", x, x, "Ground truth"), ("coupled", rec_c, x, "coupled"),
                ("decoupled", rec_d, x, "decoupled")]

    print(f"[mpanels] mode={args.mode} scene={scene_id} crop={c}@({args.y0},{args.x0}) L={args.L}")
    for tag, xx, ref, name in cols:
        save_panels(outdir, tag, xx)
        if tag != "gt":
            with torch.no_grad():
                sr = M.stokes_rmse(xx, ref)[0]; dp = M.dolp_psnr(xx, ref)[0]; ae = M.aolp_err(xx, ref)[0]
            print(f"  {name:18s} sRMSE {sr:.2f} / DoLP {dp:.1f} dB / AoLP {ae:.2f} rad", flush=True)


if __name__ == "__main__":
    main()
