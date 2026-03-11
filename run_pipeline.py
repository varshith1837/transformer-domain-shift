"""
run_pipeline.py
---------------
Single entry-point to run the full Transformer Domain Shift analysis pipeline.

Phases
------
  1  Train:   Fine-tune BERT on SST-2
  2  Eval:    Evaluate on in-domain + OOD, produce metrics + predictions.csv
  3  Length:  Sentence-length error analysis
  4  Rare:    Rare-token frequency analysis
  5  Entropy: Prediction ambiguity / entropy analysis
  6  Attn:    Attention-map heatmaps
  7  Embed:   PCA / t-SNE / layer-wise similarity

Usage
-----
    # Full pipeline (train first)
    python run_pipeline.py

    # Skip training (model already saved)
    python run_pipeline.py --skip-train

    # Quick smoke-test (debug mode, 200 samples)
    python run_pipeline.py --debug

    # Run only specific phases (comma-separated)
    python run_pipeline.py --only 3,4,5
"""

import argparse
import time
import sys


def banner(title: str):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


def main():
    parser = argparse.ArgumentParser(
        description="Transformer Domain Shift — Full Analysis Pipeline"
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip Phase 1 (model already saved to outputs/model/)"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Run in debug mode (tiny dataset, 1 epoch) for smoke-testing"
    )
    parser.add_argument(
        "--only", type=str, default=None,
        help="Comma-separated list of phases to run, e.g. '3,4,5'"
    )
    args = parser.parse_args()

    only_phases = None
    if args.only:
        only_phases = set(int(p.strip()) for p in args.only.split(","))

    def should_run(phase_num: int) -> bool:
        if only_phases is not None:
            return phase_num in only_phases
        return True

    t0 = time.time()

    # ── Phase 1: Train ────────────────────────────────────────────────────────
    if should_run(1) and not args.skip_train:
        banner("Phase 1 · Fine-tuning BERT on SST-2")
        from src.train import train
        train(debug=args.debug)

    # ── Phase 2: Evaluate ─────────────────────────────────────────────────────
    if should_run(2):
        banner("Phase 2 · In-Domain + OOD Evaluation")
        from src.evaluate import evaluate
        evaluate()

    # ── Phase 3: Length analysis ──────────────────────────────────────────────
    if should_run(3):
        banner("Phase 3 · Sentence-Length Error Analysis")
        from src.analysis.length_analysis import run_length_analysis
        run_length_analysis()

    # ── Phase 4: Rare-token analysis ──────────────────────────────────────────
    if should_run(4):
        banner("Phase 4 · Rare-Token Frequency Analysis")
        from src.analysis.rare_token_analysis import run_rare_token_analysis
        run_rare_token_analysis()

    # ── Phase 5: Ambiguity / entropy analysis ─────────────────────────────────
    if should_run(5):
        banner("Phase 5 · Prediction Ambiguity / Entropy Analysis")
        from src.analysis.ambiguity_analysis import run_ambiguity_analysis
        run_ambiguity_analysis()

    # ── Phase 6: Attention analysis ───────────────────────────────────────────
    if should_run(6):
        banner("Phase 6 · Attention Map Analysis")
        from src.analysis.attention_analysis import run_attention_analysis
        run_attention_analysis()

    # ── Phase 7: Embedding analysis ───────────────────────────────────────────
    if should_run(7):
        banner("Phase 7 · Representation Space Analysis (PCA / t-SNE / Layer-wise)")
        from src.analysis.embedding_analysis import run_embedding_analysis
        run_embedding_analysis()

    # ── Summary ───────────────────────────────────────────────────────────────
    total_min = (time.time() - t0) / 60
    banner(f"Pipeline Complete  ·  Total time: {total_min:.1f} min")
    print("\n  Outputs saved to:")
    print("    outputs/metrics/  — JSON metrics files")
    print("    outputs/plots/    — All visualizations (PNG)")
    print("    outputs/model/    — Fine-tuned model checkpoint")
    print("\n  Open notebooks/full_analysis.ipynb to see the full narrative.\n")


if __name__ == "__main__":
    main()
