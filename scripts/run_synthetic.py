import argparse
import sys
from pathlib import Path

# Ensure UTF-8 output on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))

from src.generation.filter import SyntheticDataFilter
from src.generation.synthetic import SyntheticDataGenerator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Synthetic Data Generation and Quality Filtering Pipeline"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="gemini-3.5-flash-lite",
        help="Model name for generation (default: gemini-3.5-flash-lite)",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of samples to generate (default: 5 for smoke test)",
    )
    parser.add_argument(
        "--refusal-ratio",
        type=float,
        default=0.3,
        help="Ratio of unanswerable/refusal samples (default: 0.3)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.5,
        help="Delay in seconds between API calls to avoid rate limits (default: 4.5 for 15 RPM limit)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--raw-output",
        type=str,
        default="data/processed/synthetic_raw.jsonl",
        help="Output path for raw generated samples",
    )
    parser.add_argument(
        "--filtered-output",
        type=str,
        default="data/processed/synthetic_filtered.jsonl",
        help="Output path for filtered clean samples",
    )
    parser.add_argument(
        "--skip-generation",
        action="store_true",
        help="Skip generation step and run only the filter on existing raw-output",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("🚀 ThaiTax Assistant — Synthetic Data Pipeline (Week 8)")
    print("=" * 60)

    # 1. Generation Step
    if not args.skip_generation:
        print(f"\n[Step 1/2] Generating {args.num_samples} synthetic samples...")
        print(f" - Model: {args.model_name}")
        print(f" - Refusal Ratio: {args.refusal_ratio * 100:.0f}%")
        print(f" - Delay between calls: {args.delay}s (respecting rate limits)")
        print(f" - Raw Output: {args.raw_output}")

        generator = SyntheticDataGenerator(
            model_name=args.model_name, output_path=args.raw_output
        )
        success = generator.generate(
            num_samples=args.num_samples,
            refusal_ratio=args.refusal_ratio,
            seed=args.seed,
            delay_seconds=args.delay,
        )
        print(f"✅ Generated {success}/{args.num_samples} samples successfully.")
    else:
        print("\n[Step 1/2] Skipped generation (--skip-generation set).")

    # 2. Filtering Step
    print("\n[Step 2/2] Running Data Leakage & Quality Filter...")
    print(f" - Input: {args.raw_output}")
    print(f" - Output: {args.filtered_output}")

    filter_runner = SyntheticDataFilter()
    stats = filter_runner.filter_file(
        input_path=args.raw_output, output_path=args.filtered_output
    )

    print("\n" + "=" * 60)
    print("📊 Filter Summary Report")
    print("=" * 60)
    print(f"Total Raw Processed : {stats['total']}")
    print(f"Passed Clean        : {stats['passed']}")
    print(f"Dropped (Leakage)   : {stats['dropped_leakage']}")
    print(f"Dropped (Quality)   : {stats['dropped_quality']}")
    print(f"Dropped (Schema)    : {stats['dropped_schema']}")
    print(f"Pass Rate           : {stats.get('pass_rate', 0.0)}%")
    print("=" * 60)
    print(f"🎉 Filtered dataset ready at: {args.filtered_output}\n")


if __name__ == "__main__":
    main()
