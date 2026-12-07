"""Time native-224 Model D on a rendered quartet with FP16 CUDA Graph replay."""

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exp8_rung3_adapt_and_repair import (
    DFM_CHECKS,
    build_vit_tiny_p8_wm,
    call_eval_morph_batch,
    configure_tiny_224,
    norm_u8_chw,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(
        args.run_dir / "checkpoints/forma_dfm_tiny_distilled.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = build_vit_tiny_p8_wm()
    configure_tiny_224(model)
    model.load_state_dict(checkpoint["state_dict"])
    encoder = model.encoder.eval().cuda().half()
    # Re-render two held-out requests at native resolution for steady-state timing.
    cohort = json.loads(
        (Path(__file__).resolve().parents[1] / "exp8_repair_cohort.json").read_text()
    )
    binary = Path(__file__).resolve().parents[3] / "target/release/forma-jepa"
    with tempfile.TemporaryDirectory() as tmp:
        pixels = call_eval_morph_batch(binary, cohort[:2], 224, Path(tmp))["pixels"]
    views = (
        norm_u8_chw(pixels.reshape(8, 224, 224, 3), torch.device("cuda"))
        .half()
        .reshape(2, 4, 3, 224, 224)
    )
    batch = views[0].clone()

    names = [name for name, _ in DFM_CHECKS]
    with np.load(args.run_dir / "checkpoints/forma_dfm_tiny_probes.npz") as head:
        mean = torch.from_numpy(head["mean"]).cuda()
        std = torch.from_numpy(head["std"]).cuda()
        weight = torch.from_numpy(
            np.stack([head[f"{name}_weight"] for name in names])
        ).cuda()
        bias = torch.tensor(
            [head[f"{name}_bias"].item() for name in names], device="cuda"
        )

    def predict():
        tokens = encoder(batch, return_tokens="all", pool=1)
        patches = tokens[:, 1:]
        pooled = torch.cat(
            (tokens[:, 0], patches.mean(1), patches.max(1).values), dim=1
        )
        x = (pooled.float().reshape(1, -1) - mean) / std
        return torch.sigmoid(torch.nn.functional.linear(x, weight, bias))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(20):
            predict()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = predict()
    for v in views:
        batch.copy_(v)
        graph.replay()
        torch.testing.assert_close(captured, predict(), atol=0.001, rtol=0.001)

    def latency(replay):
        samples = []
        for i in range(110):
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            batch.copy_(views[i % len(views)])
            replay()
            torch.cuda.synchronize()
            if i >= 10:
                samples.append((time.perf_counter_ns() - start) / 1e6)
        return {
            "median_ms": round(statistics.median(samples), 3),
            "p95_ms": round(float(np.percentile(samples, 95)), 3),
        }

    results = {
        "gpu": torch.cuda.get_device_name(),
        "precision": "fp16",
        "parts_per_call": 1,
        "views_per_part": 4,
        "size_px": 224,
        "timed_calls": 100,
        "scope": "Device-resident normalized quartet copy, encoder, CLS/mean/max pooling, six standardized DFM probes, host synchronization",
        "eager": latency(predict),
        "cuda_graph": latency(graph.replay),
    }
    (args.run_dir / "single_part_latency.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )
    print(json.dumps(results))


if __name__ == "__main__":
    main()
