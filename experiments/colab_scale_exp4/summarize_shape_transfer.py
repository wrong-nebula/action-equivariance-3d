"""Write the research note directly from archived scores and the training log."""

import argparse
import json
from pathlib import Path

from shape_transfer import MODELS, TARGETS, VIEWS

DISPLAY = {
    "reference": "Original rendering",
    "camera": "New camera only",
    "finish": "Uniform material, backing removed",
    "camera_finish": "Camera and finish",
    "double_camera_finish": "Camera, finish and second bore",
}


def load(p):
    return json.loads(p.read_text())


def summarize(out):
    base = load(out / "scores.json")
    calibrated = load(out / "calibrated/scores.json")
    hidden = load(out / "hidden_bore.json")
    training = load(out / "training.json")

    def entry(data, model, view, target):
        return next(
            r
            for r in data["metrics"]
            if (r["model"], r["condition"], r["target"]) == (model, view, target)
        )

    def r(data, m, v, t):
        return entry(data, m, v, t)["score"]

    def row_scores(data, m, v):
        vals = [r(data, m, v, t) for t in TARGETS]
        return " | ".join([*(f"{n:.3f}" for n in vals[:-1]), f"{vals[-1]:.1%}"])

    central = entry(calibrated, "extended", "camera_finish", "breakthrough")
    low, high = central["paired_delta_ci95"]
    findings = (
        f"With a readout fitted on both original and calibration views, the extended encoder "
        f"ranked the through-bore above its matched blind pocket in **{central['score']:.1%}** "
        f"of shifted pairs, versus **{r(calibrated, 'original', 'camera_finish', 'breakthrough'):.1%}** "
        f"for the original encoder (paired difference {central['delta_from_original'] * 100:+.1f} "
        f"percentage points, 95% interval {low * 100:+.1f} to {high * 100:+.1f}). "
        f"With an original-view-only readout, the shifted pair score was "
        f"{r(base, 'extended', 'camera_finish', 'breakthrough'):.1%}. "
        "All four numerical probes had negative R² on the combined camera and finish shift."
    )
    confirmation = out.parent / "exp4_pair_confirmation/extended.json"
    if confirmation.exists():
        held = load(confirmation)
        assert held["checkpoint_sha256"] == base["checkpoint_sha256"]["extended"]
        shifted = held["conditions"]["camera_finish"]["ridge"]
        findings += (
            f" On {held['groups']} fresh pairs the calibrated readout ranked {shifted['win_rate']:.1%} correctly. "
            f"Its validation-fitted threshold classified {shifted['standalone_accuracy']:.1%} "
            "of individual images correctly. [Independent confirmation](../exp4_pair_confirmation/REPORT.md)"
        )
    lines = [
        "# Experiment 4 extension · 3D shape from RGB under changes of view",
        "",
        findings,
        "",
        f"The original CAD encoder saw 512,000 frames. This run initialized from its weights and trained for another {training['total_steps']:,} steps on {training['fresh_frames_trained']:,} frames ({training['fresh_clips_trained']:,} disjoint four-frame clips). The docking encoder was not part of this continuation. The CAD encoder saw **{512000 + training['fresh_frames_trained']:,} frames in total**.",
        "",
        "The 12-layer ViT-Tiny used the same 128 px inputs, full patch set, Muon and SIGReg (0.06). The optimizer and learning-rate schedule restarted at initialization. The first Colab VM ended after the saved midpoint. Training resumed from step 2,048 weights with fresh optimizer moments, the globally scheduled learning rate and the next unused stream chunk. AdamW and Muon used peak learning rates of 0.0003 and 0.003. Training seed 4183 supplies a disjoint stream. For 75% of episodes in expectation, a real camera sampled an azimuth and an elevation of 28–70°, and the part had a uniform gray finish without backing. Camera and finish stayed fixed throughout each edit trajectory. The remaining episodes used the original rendering. Actions entered the predictor during training. The shape probes received RGB only.",
        "",
        "## Held-out shape test",
        "",
        "Each pair has the same bore center, radius and outer plate. One member has a blind pocket and the other a through-bore. There are 640 fit pairs, 192 validation pairs and 512 test pairs with disjoint geometry. A linear ridge readout per numerical target was fitted on the original view. Regularization was selected on validation data. The topology measure ranks each matched pair by predicted breakthrough, splitting ties evenly. Chance is 50%. The four numerical measures are R²; a negative score means the readout has more squared error than predicting the test mean. Edge ligament is the shortest planar distance between the primary bore and the plate boundary.",
        "",
        "Test cameras use 18°, 22°, 76° or 80° elevation. In the original rendering the green backing can be seen through the hole. Finish changes remove the bore color and the green backing together. In the last condition an extra blind bore is placed across the plate, leaving the primary bore unchanged. The test contains a new construction within this plate family. All labels are checked on the actual watertight mesh. The second bore has fixed radius and depth, so it subtracts a constant from volume and section area. A lower R² can reflect this systematic offset.",
        "",
        "| Condition | Encoder | Radius R² | Edge ligament R² | Volume R² | Section area R² | Breakthrough pair accuracy |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for v in VIEWS:
        for m in ("original", "extended"):
            lines.append(
                f"| {DISPLAY[v]} | {m.capitalize()} | {row_scores(base, m, v)} |"
            )
    lines += [
        "",
        "![Shape transfer measurements](shape_transfer.png)",
        "",
        "## Controls and uncertainty",
        "",
        "The under-camera-and-finish comparison below includes an 8×8 RGB average-pooling baseline (192 inputs) and a seed-99 random encoder. Each method uses the same targets and validation rule. All inputs are standardized using fit-set feature statistics. Reference-only readouts can extrapolate strongly when lighting, camera or background changes. The calibrated readout also sees one bare in-range camera per fitting shape, with separate validation examples. Its test set and encoder weights are unchanged.",
        "",
        "| Model | Reference-only radius R² | Calibrated radius R² | Reference-only breakthrough | Calibrated breakthrough | Top-10 retrieval, reference gallery |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for m in MODELS:
        v = "camera_finish"
        lines.append(
            f"| {m.capitalize()} | {r(base, m, v, 'radius'):.3f} | {r(calibrated, m, v, 'radius'):.3f} | {r(base, m, v, 'breakthrough'):.1%} | {r(calibrated, m, v, 'breakthrough'):.1%} | {base['retrieval'][m][v]['top10']:.1%} |"
        )
    lines += [
        "",
        "Retrieval asks the model to identify the exact same part across views among 512 same-topology gallery entries. Chance top-10 is 1.95%. The representation is centered on the fitting set and ranked by cosine similarity. The raw predictions, all scores, and paired 95% intervals using 1,000 shape-group bootstrap resamples are saved. Intervals describe uncertainty over test geometries for this training run.",
        "",
        "| Checkpoint | Extra frames | Original view breakthrough | Camera + finish breakthrough | Calibrated camera + finish breakthrough |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, st, data, cal, m in (
        [("Original", 0, base, calibrated, "original")]
        + [
            (
                f"{k:,} more steps",
                k,
                load(out / f"step_{k}/scores.json"),
                load(out / f"step_{k}/calibrated/scores.json"),
                "extended",
            )
            for k in (512, 2048)
        ]
        + [("Final", 4096, base, calibrated, "extended")]
    ):
        lines.append(
            f"| {label} | {st * 256:,} | {r(data, m, 'reference', 'breakthrough'):.1%} | {r(data, m, 'camera_finish', 'breakthrough'):.1%} | {r(cal, m, 'camera_finish', 'breakthrough'):.1%} |"
        )
    lines += [
        "",
        "## Can a camera see a hidden pocket?",
        "",
        "A separate confirmatory panel uses 400 fitting, 128 validation and 384 test pairs. Both members have a blind pocket drilled from below. Only the radius changes within a pair. A probe fits the radius from either upper views or underside views. Test poses are drawn independently. Pixel equality is checked before encoding. Identical renders share a prediction. For the pair-ranking task, an identical pair permits only a tie.",
        "",
        "| Model | Upper-view radius R² | Upper-view ranking | Underside radius R² | Underside ranking |",
        "|---|---:|---:|---:|---:|",
    ]
    by = {(r["model"], r["view"]): r for r in hidden["metrics"]}
    for m in MODELS:
        u, b = by[m, "upper"], by[m, "underside"]
        lines.append(
            f"| {m.capitalize()} | {u['r2']:.3f} | {u['paired_accuracy']:.1%} | {b['r2']:.3f} | {b['paired_accuracy']:.1%} |"
        )
    ties = by["extended", "upper"]["identical_rgb_pairs"]
    upper_pixels = hidden["test_pixel_differences"]["upper"]
    changed = max(upper_pixels["changed_pixels"])
    peak = max(upper_pixels["peak_channel_difference"])
    lines += [
        "",
        f"{ties}/384 upper-view pairs had byte-identical RGB, giving a maximum possible upper-view pair score of {1 - ties / (2 * 384):.1%} on this panel. The corresponding count below was {by['extended', 'underside']['identical_rgb_pairs']}/384.",
        "",
        f"Across all upper-view pairs, at most {changed} of 16,384 pixels differed within a pair, and the largest single-channel difference was {peak} on the 0–255 scale.",
        "",
        "## Reproduction",
        "",
        "Build the release `forma-jepa` binary. Run [the CAD continuation](../../colab_scale_exp4/continue_cad_vision.py) using the original 512k-CAD-frame checkpoint, a new output directory and the binary. For the main evaluation, run [shape transfer](../../colab_scale_exp4/shape_transfer.py) with `extract` and `score`, passing the same feature cache and extended checkpoint. Run the [hidden-pocket test](../../colab_scale_exp4/hidden_bore.py) with `extract` and `score` in its own cache. The final protocol uses one continuation seed and changes both data volume and rendering diversity. It does not isolate the effect of either intervention on its own.",
        "",
        "[Full scores and checkpoint hashes](scores.json) · [Calibrated probes](calibrated/scores.json) · [Hidden-pocket metrics](hidden_bore.json) · [First-segment log](training_first_segment.log) · [Midpoint weights](step_2048/cad3d_midpoint.pt) · [Second-segment log](training.jsonl) · [Checkpoint](cad3d_extended.pt)",
    ]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    summarize(p.parse_args().out)
