"""Clean and enrich historical support ticket CSVs with normalized categories and metadata."""

import argparse
import os
import random
import re

import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRODUCTS = [
    "Dell Laptop",
    "HP Printer",
    "Canon Camera",
    "Samsung Galaxy Phone",
    "iPhone",
    "MacBook Pro",
    "Lenovo ThinkPad",
    "LG Smart TV",
    "Sony Headphones",
    "Microsoft Surface",
    "Asus Router",
    "Cisco Switch",
    "Windows PC",
    "Office 365",
    "Outlook",
]

CATEGORY_MAP = {
    "Technical issue": "Technical Support",
    "Technical Issue": "Technical Support",
    "Product inquiry": "General Inquiry",
    "Product Inquiry": "General Inquiry",
    "Refund request": "Billing",
    "Cancellation request": "Account Management",
    "Billing inquiry": "Billing",
    "Payment problem": "Billing",
    "Shipping issue": "Customer Service",
}

DEPARTMENT_MAP = {
    "Technical Support": "Technical Support",
    "Billing": "Finance",
    "Account Management": "Account",
    "Customer Service": "Support",
    "General Inquiry": "Support",
}

DEFAULT_RESOLUTION = {
    "Technical Support": "Restart the device. Update the software. Contact IT if the issue persists.",
    "Billing": "Verify payment information. Review transaction history. Contact Finance.",
    "Account Management": "Verify account ownership. Process account request. Notify customer.",
    "Customer Service": "Review customer request. Contact customer if more information is required.",
    "General Inquiry": "Provide the requested information to the customer.",
}

ETA_MAP = {
    "Technical Support": "2 Hours",
    "Billing": "24 Hours",
    "Account Management": "4 Hours",
    "Customer Service": "8 Hours",
    "General Inquiry": "1 Hour",
}


def clean_text(text: str, rng: random.Random) -> str:
    value = str(text)
    value = value.replace("{product_purchased}", rng.choice(PRODUCTS))
    value = value.replace("{customer_name}", "Customer")
    value = value.replace("{ticket_id}", "")
    return re.sub(r"\s+", " ", value).strip()


def extract_keywords(text: str) -> str:
    words = [w for w in re.findall(r"[a-zA-Z]+", text.lower()) if len(w) > 4]
    return ", ".join(words[:5])


def prepare_dataset(input_path: str, output_path: str, seed: int = 42) -> int:
    rng = random.Random(seed)
    df = pd.read_csv(input_path)
    df["text"] = df["text"].apply(lambda t: clean_text(t, rng))
    df = df.dropna(subset=["text"]).drop_duplicates(subset=["text"])

    df["category"] = df["category"].replace(CATEGORY_MAP)
    df["department"] = df["category"].map(DEPARTMENT_MAP).fillna("Support")
    df["resolution"] = df["category"].map(DEFAULT_RESOLUTION).fillna("Investigate the issue.")
    df["resolution_time"] = df["category"].map(ETA_MAP).fillna("24 Hours")
    df["ticket_type"] = "Incident"
    df["status"] = "Closed"
    df["keywords"] = df["text"].apply(extract_keywords)

    df.to_csv(output_path, index=False)
    return len(df)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and clean ticket dataset.")
    parser.add_argument(
        "--input", default=os.path.join(ROOT_DIR, "data", "historical_tickets.csv")
    )
    parser.add_argument(
        "--output", default=os.path.join(ROOT_DIR, "data", "historical_tickets_clean.csv")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    total = prepare_dataset(args.input, args.output, seed=args.seed)
    print(f"Dataset prepared successfully ({total} tickets -> {args.output})")


if __name__ == "__main__":
    main()
