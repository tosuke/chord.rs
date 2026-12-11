"""Compare the published Torch genre heads with the Rust+ggml head."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from safetensors.torch import load_file, save_file
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=Path("target/release/tsumugi-ggml"))
    parser.add_argument("--ggml-model", type=Path, default=None,
                        help="GGUF model passed to the Rust binary (defaults to --model; accepts tsumugi-genres.gguf bundle)")
    parser.add_argument("--reference", type=Path,
                        help="Tsumugi-Genres source checkout, if the package is not installed")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--audio", type=Path)
    inputs.add_argument("--features", type=Path)
    inputs.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--encoder", type=Path, help="local SheetSage2-Refined model for --audio")
    parser.add_argument("--save-features", type=Path)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    if min(args.threads, args.runs, args.seconds) <= 0:
        parser.error("thread count, runs, and seconds must be positive")
    if args.reference:
        sys.path.insert(0, str(args.reference.resolve()))
    # Load the actual upstream head implementation without importing its
    # audio dependencies when comparing a cached or synthetic input.
    if args.reference and not args.audio:
        import runpy
        GenreHead = runpy.run_path(str(args.reference / "tsumugi_genres/head.py"))["GenreHead"]
    else:
        from tsumugi_genres.head import GenreHead

    torch.set_num_threads(args.threads)
    cfg = json.loads((args.model / "config.json").read_text())
    if args.audio:
        from sheetsage2_refined.beats import encode_windows
        from sheetsage2_refined.transcribe import load_waveform
        from tsumugi_genres import HeadGenres
        from tsumugi_genres.genres import per_second

        reference = HeadGenres.load(args.model, device="cpu", encoder_model=args.encoder)
        wave = load_waveform(args.audio)
        with torch.inference_mode():
            features = per_second(encode_windows(reference.encoder, wave, reference.device), cfg["layers"])
    elif args.features:
        features = load_file(str(args.features))["features"]
    else:
        rng = torch.Generator().manual_seed(42)
        features = torch.randn(len(cfg["layers"]), args.seconds, 1024, generator=rng).half().float()

    if args.save_features:
        save_file({"features": features.contiguous()}, str(args.save_features))

    state = load_file(str(args.model / cfg["weights"]))
    heads = []
    for member in range(cfg["members"]):
        prefix = f"member{member}."
        head = GenreHead(len(cfg["layers"]), len(cfg["genres"]), d=cfg["d"], heads=cfg["heads"])
        head.load_state_dict({key.removeprefix(prefix): val for key, val in state.items()
                              if key.startswith(prefix)})
        heads.append(head.eval())

    def torch_scores():
        return torch.stack([head(features[None]).sigmoid()[0] for head in heads]).mean(0)

    timings = []
    with torch.inference_mode():
        scores = torch_scores()
        for _ in range(args.runs):
            start = time.perf_counter()
            scores = torch_scores()
            timings.append((time.perf_counter() - start) * 1000)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "features.safetensors"
        save_file({"features": features.contiguous()}, str(path))
        ggml_model = args.ggml_model or args.model
        result = json.loads(subprocess.check_output([
            str(args.binary.resolve()), "genres-features", str(ggml_model), str(path),
            str(args.threads), str(args.runs),
        ]))

    rust_by_id = {genre["id"]: genre["score"] for genre in result["genres"]}
    rust_scores = torch.tensor([rust_by_id[genre["id"]] for genre in cfg["genres"]])
    error = (scores - rust_scores).abs().max().item()
    torch_ms = statistics.median(timings)
    ggml_ms = statistics.median(result["timings_ms"])
    print(json.dumps({
        "input": "audio" if args.audio else "cached" if args.features else "synthetic",
        "seconds": features.shape[1],
        "threads": args.threads,
        "runs": args.runs,
        "max_abs_error": error,
        "torch_median_ms": torch_ms,
        "ggml_median_ms": ggml_ms,
        "ggml_over_torch": ggml_ms / torch_ms,
    }, indent=2))
    torch.testing.assert_close(rust_scores, scores, rtol=0, atol=args.atol)


if __name__ == "__main__":
    main()
