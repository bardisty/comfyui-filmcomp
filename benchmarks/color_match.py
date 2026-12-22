"""How close Match Film Look's color match gets to a known answer, and whether a change makes it better or worse.

A change to the color match that fixes one shot often costs another, and a test can only pin one shot at a time. This
scores it over many cases, on two versions of the code.

  Real footage   One crop of a clip is graded with a known cast and saturation, then matched to another crop of the same
                 clip. The right result is the crop before the grade. The two crops show different things, as a film and a
                 render do, so a perfect score isn't possible. 8 clips, 4 pairs of crops, 6 grades: 192 cases.
                 "No match" is the error of the graded crop as it is.
  Red surface    The same red covers different shares of the film and the render, which already match (#140). The right
                 result is the render unchanged.

    python benchmarks/color_match.py                   this checkout
    python benchmarks/color_match.py --against main    this checkout, compared case by case with main

Errors are in 8-bit codes. It runs on the CPU, with the test suite's stand-ins for ComfyUI, so it needs the test
environment from CONTRIBUTING.md.
"""
import argparse
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "example_workflows" / "media"
CLIPS = ["convertible", "convertible_h3_render", "dancer_1949", "freeway_sign", "paris_carriage", "paris_carriage_render",
         "traffic", "white_sands_walker"]
# film crop, render crop: x0, x1, y0, y1 as fractions of the frame
PAIRS = {"left > right": ((0, .6, 0, 1), (.4, 1, 0, 1)), "right > left": ((.4, 1, 0, 1), (0, .6, 0, 1)),
         "top > bottom": ((0, 1, 0, .7), (0, 1, .3, 1)), "bottom > top": ((0, 1, .3, 1), (0, 1, 0, .7))}
# the render's cast (R, G, B in codes) and its saturation. The match has to undo both.
GRADES = {"warm": ((8, 0, -8), 1.0), "cool": ((-8, 0, 8), 1.0), "green": ((-4, 4, -4), 1.0), "muted": ((0, 0, 0), .85),
          "vivid": ((0, 0, 0), 1.2), "cool and vivid": ((-6, 0, 6), 1.2)}
SHARES = [(.30, .30), (.40, .45), (.45, .55), (.50, .50), (.20, .60), (.60, .20)]    # the red's share of film, render
FRAMES, LONG_EDGE = 6, 480


def footage(name):
    import av
    import numpy as np
    import torch
    import torch.nn.functional as F
    with av.open(str(MEDIA / f"{name}.mp4")) as clip:
        frames = [f.to_ndarray(format="rgb24") for f in clip.decode(video=0)]
    picked = [frames[round(i)] for i in np.linspace(0, len(frames) - 1, FRAMES)]
    x = torch.from_numpy(np.stack(picked)).float().movedim(-1, 1) / 255
    scale = min(1, LONG_EDGE / max(x.shape[2:]))
    return F.interpolate(x, scale_factor=scale, mode="area").movedim(1, -1)


def crop(frames, box):
    h, w = frames.shape[1:3]
    x0, x1, y0, y1 = box
    return frames[:, round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)]


def score(tree):
    """Every case's error, measured with the filmcomp package in `tree`."""
    sys.path[:0] = [str(tree), str(ROOT / "tests")]
    import conftest  # noqa: F401  (stands in for ComfyUI)
    import torch
    from filmcomp import look
    assert Path(look.__file__).is_relative_to(tree), look.__file__

    look.comfy.model_management.get_torch_device = lambda: "cpu"
    look.io.NodeOutput = lambda *args, **kw: args

    def match(render, film):
        return look.MatchFilmLook.execute(render, film, False, 0.0, 0.0, False, 1.0)[0]

    def chroma(x):
        return 255 * (x - look._luma(x)[..., None])

    real, unmatched = {}, {}
    for name in CLIPS:
        clip = footage(name)
        for pair, (film_box, render_box) in PAIRS.items():
            film, truth = crop(clip, film_box), crop(clip, render_box)
            for grade, (cast, saturation) in GRADES.items():
                y = look._luma(truth)[..., None]
                shift = torch.tensor(cast) / 255
                render = (y + saturation * (truth - y) + shift - look._luma(shift)).clamp(0, 1)
                render = (render * 255).round() / 255
                case = f"{name}, {pair}, {grade}"
                real[case] = float((chroma(match(render, film)) - chroma(truth)).norm(dim=-1).mean())
                unmatched[case] = float((chroma(render) - chroma(truth)).norm(dim=-1).mean())

    def surface(share, seed, n=6, h=96, w=128):
        """Gray from dark to light, with red over `share` of the width, and a little grain."""
        g = torch.Generator().manual_seed(seed)
        red = torch.arange(w) < round(share * w)
        x = torch.linspace(.2, .8, h)[None, :, None, None].expand(n, h, w, 3) + 0
        d = torch.tensor([30., -8., -8.]) / 255
        x[:, :, red] += d - look._luma(d)
        return (x + .01 * torch.randn(x.shape, generator=g)).clamp(0, 1), red

    synthetic = {}
    for film_share, render_share in SHARES:
        reds, grays = [], []
        for seed in range(12):
            film, _ = surface(film_share, 2 * seed)
            render, red = surface(render_share, 2 * seed + 1)
            moved = chroma(match(render, film)) - chroma(render)
            reds.append(moved[:, :, red].mean((0, 1, 2)).norm())
            grays.append(moved[:, :, ~red].mean((0, 1, 2)).norm())
        synthetic[f"{film_share:.0%} / {render_share:.0%}"] = [float(torch.stack(v).median()) for v in (reds, grays)]
    return {"real": real, "unmatched": unmatched, "synthetic": synthetic}


def scored(tree):
    """score() in its own process, so that two trees never share a filmcomp module."""
    out = subprocess.run([sys.executable, __file__, "--score", str(tree)], check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(out.stdout.splitlines()[-1])


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")
    print()


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def report(new, old=None, ref=None):
    names = [ref, "this checkout"] if old else ["this checkout"]
    runs = [old, new] if old else [new]

    print(f"\nReal footage, mean chroma error over {len(new['real'])} cases\n")
    groups = {"all": lambda k: True, **{c: (lambda k, c=c: k.split(", ")[0] == c) for c in CLIPS},
              **{g: (lambda k, g=g: k.split(", ")[2] == g) for g in GRADES}}
    scores = [new["unmatched"], *(r["real"] for r in runs)]
    table(["Cases", "no match", *names], [[g, *(f"{mean(v for k, v in s.items() if test(k)):.2f}" for s in scores)]
                                          for g, test in groups.items()])
    if old:
        change = {k: new["real"][k] - old["real"][k] for k in new["real"]}
        print(f"Better by over 0.3 codes: {sum(v < -.3 for v in change.values())}. "
              f"Worse by over 0.3 codes: {sum(v > .3 for v in change.values())}.\n")
        worst = sorted((k for k in change if change[k] > .05), key=change.get, reverse=True)[:5]
        if worst:
            table(["Largest losses", *names], [[k, f"{old['real'][k]:.2f}", f"{new['real'][k]:.2f}"] for k in worst])

    print("The same red over different shares of the film and the render: how far the match moves it, and the grays\n")
    table(["Film / render", *(f"{part}, {n}" for part in ("red", "grays") for n in names)],
          [[k, *(f"{r['synthetic'][k][i]:.1f}" for i in (0, 1) for r in runs)] for k in new["synthetic"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--against", metavar="REF", help="also score this git ref, and compare")
    ap.add_argument("--score", metavar="TREE", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.score:
        print(json.dumps(score(Path(args.score).resolve())))
        return
    old = None
    if args.against:
        with tempfile.TemporaryDirectory() as tree:
            files = subprocess.run(["git", "-C", str(ROOT), "archive", args.against, "filmcomp"], check=True,
                                   stdout=subprocess.PIPE).stdout
            tarfile.open(fileobj=io.BytesIO(files)).extractall(tree, filter="data")
            old = scored(tree)
    report(scored(ROOT), old, args.against)


if __name__ == "__main__":
    main()
