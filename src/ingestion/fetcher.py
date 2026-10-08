import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import httpx

# ค่าคงที่สำหรับ Polite Scraping
DEFAULT_USER_AGENT = (
    "ThaiTaxAssistantBot/0.1 (+https://github.com/jarun/thai_tax_assistant)"
)
DEFAULT_TIMEOUT = 15.0
DEFAULT_DELAY = 1.5  # หน่วงเวลาอย่างน้อย 1.5 วินาที


def fetch_url(
    url: str,
    output_path: Path,
    metadata_path: Path,
    force: bool = False,
    max_retries: int = 3,
) -> bool:
    if output_path.exists() and metadata_path.exists() and not force:
        print(f"Skipping (already exists): {output_path.name}")
        return False

    headers = {"User-Agent": DEFAULT_USER_AGENT}
    response = None
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Fetching: {url} (attempt {attempt}/{max_retries})")
            time.sleep(DEFAULT_DELAY)

            response = httpx.get(
                url, headers=headers, timeout=DEFAULT_TIMEOUT, follow_redirects=True
            )
            response.raise_for_status()
            break
        except Exception as err:
            print(f"Attempt {attempt} failed: {err}")
            if attempt < max_retries:
                sleep_time = 2**attempt
                print(f"Waiting {sleep_time}s before retrying...")
                time.sleep(sleep_time)
            else:
                print(f"Failed to fetch {url} after {max_retries} attempts.")
                return False

    if response is None:
        return False

    content_bytes = response.content
    sha256_hash = hashlib.sha256(content_bytes).hexdigest()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    # Save raw data
    output_path.write_bytes(content_bytes)

    metadata = {
        "url": url,
        "file_name": output_path.name,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "http_status": response.status_code,
        "content_type": response.headers.get("content-type", ""),
        "sha256": sha256_hash,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Saved: {output_path.name} (SHA-256: {sha256_hash[:8]}...)")
    return True


if __name__ == "__main__":
    target_url = "https://www.rd.go.th/5937.html"
    raw_dir = Path("data/raw")

    output_file = raw_dir / "pit_general_info.html"
    metadata_file = raw_dir / "pit_general_info.meta.json"

    print("--- Starting Test Fetch ---")
    success = fetch_url(target_url, output_file, metadata_file)
    if success:
        print("Test fetch completed successfully!")
