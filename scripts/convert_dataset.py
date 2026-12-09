"""Convert raw Kaggle customer support ticket CSV into the internal RAG schema."""

import argparse
import os

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def convert_dataset(input_path: str, output_path: str) -> int:
    df = pd.read_csv(input_path)
    converted = pd.DataFrame(
        {
            "text": df["Ticket Description"],
            "category": df["Ticket Type"],
            "priority": df["Ticket Priority"],
            "resolution": df["Resolution"],
            "resolution_time": df["Time to Resolution"],
        }
    )
    converted = converted.dropna().drop_duplicates(subset=["text"])
    converted.to_csv(output_path, index=False)
    return len(converted)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw Kaggle support dataset.")
    parser.add_argument(
        "--input",
        default=os.path.join(ROOT_DIR, "data", "customer_support_tickets.csv"),
    )
    parser.add_argument(
        "--output",
        default=os.path.join(ROOT_DIR, "data", "historical_tickets_new.csv"),
    )
    args = parser.parse_args()

    total = convert_dataset(args.input, args.output)
    print(f"Dataset converted successfully ({total} tickets -> {args.output})")


if __name__ == "__main__":
    main()
