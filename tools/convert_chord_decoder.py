"""Export the official Chords release's decoder data for the Rust runtime."""

import argparse
import json
from pathlib import Path

from tsumugi_chords.chords import FAMILIES, QUALITY_FAMILY
from tsumugi_chords.decode import ChordDecoder
from tsumugi_chords.theory import QUALITIES, chord_to_mir_eval, chord_tone_templates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = json.loads((args.model / "config.json").read_text())["chord_tracker"]
    expected = {
        "gamma_dur": 2.0, "gamma_pos": 1.0, "lam": 1.0,
        "max_beats": 8.0, "long_beats": 4.0, "nct_penalty": 8.0,
    }
    if config["decoding"] != expected:
        parser.error("decoder options differ from the supported Tsumugi-Chords release")
    decoder = ChordDecoder(args.model / config["tables"], args.model / config["bigram"], config["decoding"])
    data = {
        "qualities": QUALITIES,
        "family": QUALITY_FAMILY.tolist(),
        "family_names": FAMILIES,
        "labels": [[chord_to_mir_eval(0, quality, bass) for bass in range(12)] for quality in QUALITIES],
        "tones": chord_tone_templates().astype(int).tolist(),
        "table": {key: value.tolist() for key, value in decoder.tables.items()},
        "transition": decoder.lm.tolist(),
    }
    with args.output.open("x") as file:
        json.dump(data, file, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    main()
