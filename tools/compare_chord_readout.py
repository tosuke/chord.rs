"""Compare the released Chords query readout on identical inputs."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/tsumugi-ggml"))
    parser.add_argument("--ggml-model", type=Path, default=None,
                        help="GGUF model passed to the Rust binary (defaults to --model; accepts tsumugi-chords.gguf bundle)")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--queries", type=Path)
    inputs.add_argument("--steps", type=int, default=188)
    inputs.add_argument("--audio", type=Path)
    parser.add_argument("--annotations", type=Path, help="beats, downbeats, and keys JSON for --audio")
    parser.add_argument("--save-queries", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=15)
    parser.add_argument("--atol", type=float, default=1e-4)
    args = parser.parse_args()
    if min(args.threads, args.runs, args.steps) <= 0:
        parser.error("thread count, runs, and steps must be positive")
    torch.set_num_threads(args.threads)
    cfg = json.loads((args.model / "config.json").read_text())
    state = load_file(str(args.model / cfg["chord_tracker"]["model"]))
    if args.audio:
        if not args.annotations:
            parser.error("--audio requires --annotations")
        from tsumugi_chords.axis import load_stereo
        from tsumugi_chords.note_chords import load_note_chords, song_logits

        model = load_note_chords(args.model / cfg["chord_tracker"]["model"])
        batches = []

        def collect_queries(_module, _inputs, output):
            batches.append(output[:, :, -4:].reshape(-1, 4, 256).contiguous())

        info = json.loads(args.annotations.read_text())
        with model.notes.norm.register_forward_hook(collect_queries):
            song_logits(model, load_stereo(args.audio), info)
        queries = torch.cat(batches)
    elif args.queries:
        queries = load_file(str(args.queries))["queries"]
    else:
        queries = torch.randn(args.steps, 4, 256, generator=torch.Generator().manual_seed(42))

    if args.save_queries:
        save_file({"queries": queries.contiguous()}, str(args.save_queries))

    def linear(x, name):
        return F.linear(x, state[f"{name}.weight"], state[f"{name}.bias"])

    def torch_logits():
        merged = linear(queries.flatten(1), "merge")
        up = F.conv_transpose1d(merged.T[None], state["up.weight"], state["up.bias"], stride=4)[0].T
        hidden = F.layer_norm(up, (256,), state["adapter.0.weight"], state["adapter.0.bias"])
        adapter = linear(F.gelu(linear(hidden, "adapter.1")), "adapter.4")
        return linear(up + adapter, "out")

    timings = []
    with torch.inference_mode():
        reference = torch_logits()
        for _ in range(args.runs):
            start = time.perf_counter()
            reference = torch_logits()
            timings.append((time.perf_counter() - start) * 1000)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "queries.safetensors"
        save_file({"queries": queries.contiguous()}, str(path))
        ggml_model = args.ggml_model or args.model
        result = json.loads(subprocess.check_output([
            str(args.binary.resolve()), "chords-queries", str(ggml_model), str(path),
            str(args.threads), str(args.runs),
        ]))

    logits = torch.tensor(result["logits"])
    torch_ms = statistics.median(timings)
    ggml_ms = statistics.median(result["timings_ms"])
    print(json.dumps({
        "input": "audio" if args.audio else "cached" if args.queries else "synthetic",
        "steps": queries.shape[0],
        "threads": args.threads,
        "runs": args.runs,
        "max_abs_error": (reference - logits).abs().max().item(),
        "torch_median_ms": torch_ms,
        "ggml_median_ms": ggml_ms,
        "ggml_over_torch": ggml_ms / torch_ms,
    }, indent=2))
    torch.testing.assert_close(logits, reference, rtol=0, atol=args.atol)


if __name__ == "__main__":
    main()
