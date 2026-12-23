"""Compare SAD, 5x5 census/Hamming block matching and StereoSGBM."""
import argparse
from pathlib import Path
import csv
import time
import numpy as np
import cv2 as cv
from download_scenes import SCENES

WINDOWS = (5, 9, 15)
METHODS = ("SAD", "Census", "SGBM")
OUT = Path("results")
HAMMING = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)

def load_pfm(path):
    """Read a grayscale PFM file; PFM scanlines are stored bottom to top."""
    with open(path, "rb") as f:
        if f.readline().strip() != b"Pf":
            raise ValueError("Expected a grayscale PFM")
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        d = np.fromfile(f, dtype="<f4" if scale < 0 else ">f4")
    # Middlebury GT floats already store pixel disparity; use scale sign for endianness.
    return np.flipud(d.reshape(h, w)).copy()

def calibration(path):
    data = dict(line.split("=",1) for line in path.read_text().splitlines() if "=" in line)
    return {"ndisp": int(data["ndisp"]), "f": float(data["cam0"].lstrip("[").split()[0]),
            "baseline_mm": float(data["baseline"]), "doffs": float(data["doffs"])}

def census(image):
    """Encode the signs of the 24 neighbor comparisons in a 5x5 patch."""
    h, w = image.shape
    border = np.pad(image, 2, mode="edge")
    result = np.zeros_like(image, dtype=np.uint32)
    bit = 0
    for dy in range(5):
        for dx in range(5):
            if (dy, dx) == (2, 2):
                continue
            result |= ((border[dy:dy+h, dx:dx+w] < image).astype(np.uint32) << bit)
            bit += 1
    return result

def local_match(left, right, disparities, kind):
    """Winner-takes-all over disparity candidates, aggregating each window size."""
    h, w = left.shape
    best = {k: np.full((h,w), np.inf, dtype=np.float32) for k in WINDOWS}
    estimate = {k: np.full((h,w), -1, dtype=np.float32) for k in WINDOWS}
    if kind == "Census":
        left, right = census(left), census(right)
    for d in range(min(disparities, w)):
        # Shift the right image by d. A left pixel x matches right pixel x-d.
        cost = np.full((h,w), 10000., np.float32)
        if kind == "SAD":
            cost[:,d:] = cv.absdiff(left[:,d:], right[:,:w-d])
        else:
            xor = left[:,d:] ^ right[:,:w-d]
            cost[:,d:] = (HAMMING[xor & 255] +
                          HAMMING[(xor >> 8) & 255] +
                          HAMMING[(xor >> 16) & 255])
        for k in WINDOWS:
            score = cv.boxFilter(cost, cv.CV_32F, (k,k), normalize=False,
                                 borderType=cv.BORDER_REPLICATE)
            score[:,:d] = np.inf
            update = score < best[k]
            best[k][update] = score[update]
            estimate[k][update] = d
    return estimate

def sgbm(left, right, disparities, window):
    n = int(np.ceil(disparities/16))*16
    matcher = cv.StereoSGBM_create(minDisparity=0, numDisparities=n, blockSize=window,
              P1=8*window*window, P2=32*window*window, disp12MaxDiff=1,
              uniquenessRatio=10, speckleWindowSize=0, speckleRange=0,
              mode=cv.STEREO_SGBM_MODE_SGBM)
    return matcher.compute(left, right).astype(np.float32)/16.

def regions(gt, mask):
    """Fixed GT-based regions: four-neighbor disparity jump, in quarter pixels."""
    # Exclude pixels without four valid neighbors from the edge/flat study.
    valid = np.zeros_like(mask)
    valid[1:-1,1:-1] = (mask[1:-1,1:-1] & mask[:-2,1:-1] &
        mask[2:,1:-1] & mask[1:-1,:-2] & mask[1:-1,2:])
    g = np.where(mask, gt, 0.)
    jump = np.zeros_like(g)
    center = g[1:-1,1:-1]
    jump[1:-1,1:-1] = np.maximum.reduce([abs(center-g[:-2,1:-1]),
        abs(center-g[2:,1:-1]),abs(center-g[1:-1,:-2]),abs(center-g[1:-1,2:])])
    return {"all": mask, "edge": valid & (jump > 1.0), "flat": valid & (jump <= .25)}

def measures(pred, gt, selectors):
    # Count invalid predictions as failures; never silently discard failures.
    with np.errstate(invalid="ignore"):
        bad = (~np.isfinite(pred)) | (pred < 0) | (np.abs(pred-gt) > 2.)
    return {name: (int(np.count_nonzero(bad & sel)), int(sel.sum()))
            for name, sel in selectors.items()}

def plot_scene(scene, color, gt, valid, all_maps, cal):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    vmax = float(np.percentile(gt[valid], 99.5))
    cmap = matplotlib.colormaps["turbo"].copy()
    cmap.set_bad("#dddddd")
    fig, axes = plt.subplots(3, 4, figsize=(12,7.5), constrained_layout=True)
    for i, method in enumerate(METHODS):
        for j, k in enumerate(WINDOWS):
            axes[i,j+1].imshow(np.ma.masked_where(all_maps[method][k] < 0, all_maps[method][k]),
                                cmap=cmap, vmin=0, vmax=vmax)
            axes[i,j+1].set_title(f"{method} / {k}x{k}", fontsize=10)
    axes[0,0].imshow(cv.cvtColor(color,cv.COLOR_BGR2RGB))
    axes[0,0].set_title("Left camera")
    axes[1,0].imshow(np.ma.masked_where(~valid,gt), cmap=cmap,vmin=0,vmax=vmax)
    axes[1,0].set_title("Ground truth")
    dep = all_maps["SGBM"][9]
    z = np.full(gt.shape, np.nan, np.float32)
    ok = (dep >= 0) & np.isfinite(dep) & (dep+cal["doffs"]>0)
    z[ok] = cal["f"] * cal["baseline_mm"] / (dep[ok]+cal["doffs"]) / 1000.
    d = axes[2,0].imshow(z,cmap="viridis_r")
    axes[2,0].set_title("SGBM depth / m")
    fig.colorbar(d,ax=axes[2,0],shrink=.58)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"{scene} | disparity (0–{vmax:.1f} quarter pixels)")
    fig.savefig(OUT/f"{scene}_maps.jpg",dpi=135)
    plt.close(fig)
    # Store the three primary disparity maps in a compact lossless 16-bit format.
    # Zero denotes invalid; valid disparity is (pixel_value - 1)/16.
    for method in METHODS:
        p = all_maps[method][9]
        enc=np.where(np.isfinite(p)&(p>=0),np.round(p*16)+1,0).astype(np.uint16)
        cv.imwrite(str(OUT/f"{scene}_{method}_w9.png"),enc)

def evaluate(root, chosen):
    OUT.mkdir(exist_ok=True)
    rows = []
    for scene in chosen:
        folder = root/scene
        color = cv.imread(str(folder/"im0.png"))
        right = cv.imread(str(folder/"im1.png"),cv.IMREAD_GRAYSCALE)
        if color is None or right is None:
            raise OSError(f"Missing image pair: {folder}")
        left = cv.cvtColor(color, cv.COLOR_BGR2GRAY)
        gt = load_pfm(folder/"disp0GT.pfm")
        mask_img = cv.imread(str(folder/"mask0nocc.png"),cv.IMREAD_GRAYSCALE)
        if gt.shape != left.shape or right.shape != left.shape or mask_img is None:
            raise ValueError(f"Image/GT size mismatch: {scene}")
        valid = np.isfinite(gt) & (gt >= 0) & (mask_img == 255)
        selectors = regions(gt, valid)
        cal = calibration(folder/"calib.txt")
        print(f"{scene}: {left.shape[1]}x{left.shape[0]}, search 0..{cal['ndisp']-1}, {int(valid.sum())} scored pixels",flush=True)
        all_maps = {}
        for method in ("SAD","Census"):
            start = time.perf_counter()
            all_maps[method]=local_match(left,right,cal["ndisp"],method)
            print(f"  {method}: {time.perf_counter()-start:.1f} s",flush=True)
        # SGBM requires numDisparities to be divisible by sixteen. Mask values
        # beyond the dataset search range so its valid range matches the others.
        all_maps["SGBM"] = {k: sgbm(left,right,cal["ndisp"],k) for k in WINDOWS}
        for p in all_maps["SGBM"].values():
            p[p >= cal["ndisp"]] = -1
        for method in METHODS:
            for k in WINDOWS:
                results = measures(all_maps[method][k],gt,selectors)
                for region,(wrong,n) in results.items():
                    rows.append(dict(scene=scene, method=method, window=k, region=region,
                      bad=wrong, pixels=n, bad_pct=100*wrong/n if n else float("nan")))
                print(f"  {method} w{k}: bad2={rows[-3]['bad_pct']:.2f}%",flush=True)
        plot_scene(scene,color,gt,valid,all_maps,cal)
    with (OUT/"bad_pixels.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["scene","method","window","region","bad","pixels","bad_pct"])
        writer.writeheader();writer.writerows(rows)
    if tuple(chosen)==SCENES:
        from report import summarize
        summarize(rows, OUT)
    else:
        print("Single-scene demo saved results; run all five for the complete report.")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("MiddEval3/trainingQ"))
    p.add_argument("--scene",choices=SCENES,help="Optional single-scene demo")
    p.add_argument("--out",type=Path,default=Path("results"))
    args=p.parse_args()
    OUT=args.out
    evaluate(args.data, [args.scene] if args.scene else SCENES)
