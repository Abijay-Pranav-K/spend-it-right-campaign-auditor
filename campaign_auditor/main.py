"""CLI entry point for Campaign Auditor: end-to-end demo and API server."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import uvicorn

from campaign_auditor.auditor import audit_creator
from campaign_auditor.data import generate_synthetic_dataset, get_sample_campaigns


def run_demo() -> None:
    """Run an end-to-end demonstration across all synthetic test creators."""
    csv_path = Path(__file__).resolve().parent / "data" / "sample_creators.csv"
    df = generate_synthetic_dataset(output_csv_path=csv_path)
    campaigns = get_sample_campaigns()
    protein_campaign = campaigns[0]

    print("=== Campaign Auditor End-to-End Demonstration ===")
    print(f"Campaign: {protein_campaign['brand_name']} — {protein_campaign['product']}")
    print(f"Dataset: {csv_path} (is_synthetic=True, {len(df)} rows)\n")

    for creator_id, group in df.groupby("creator_id"):
        res = audit_creator(str(creator_id), group, protein_campaign)
        print(
            f"- {res.creator_id}: overall={res.overall_assessment} | "
            f"metric={res.metric_analysis.status} (anomalies={len(res.metric_analysis.anomalies)}) | "
            f"content={res.content_analysis.relevance} (sim={res.content_analysis.similarity_score})"
        )

    # Print full JSON for one creator to verify unified schema.
    sample_res = audit_creator(
        "creator_fitness_steady",
        df[df["creator_id"] == "creator_fitness_steady"],
        protein_campaign,
    )
    print("\n=== Sample Unified JSON Output (creator_fitness_steady) ===")
    print(json.dumps(sample_res.model_dump(), indent=2, default=str)[:1800] + "\n...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Campaign Auditor CLI")
    parser.add_argument(
        "--mode",
        choices=["demo", "serve"],
        default="demo",
        help="Run end-to-end demo or start the FastAPI server.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.mode == "serve":
        uvicorn.run("campaign_auditor.api.app:app", host=args.host, port=args.port, reload=False)
    else:
        run_demo()


if __name__ == "__main__":
    main()
