from pathlib import Path

import trafilatura
from bs4 import BeautifulSoup


def load_html_file(file_path: str | Path) -> str:
    return Path(file_path).read_text(encoding="utf-8")


def parse_with_bs4(html_content: str) -> str:
    soup = BeautifulSoup(html_content, "html.parser")
    bs4_result = soup.get_text(separator="\n", strip=True)
    return bs4_result


def parse_with_trafilatura(html_content: str) -> str:
    trafilatura_result = trafilatura.extract(html_content)
    return trafilatura_result or ""


def print_comparison(bs4_result: str, traf_text: str) -> None:
    print("=" * 60)
    print("PARSER COMPARISON SUMMARY")
    print("=" * 60)
    print(f"BeautifulSoup Result Length: {len(bs4_result)} characters")
    print(f"Trafilatura Result Length: {len(traf_text)} characters")
    diff = len(bs4_result) - len(traf_text)
    print(f"Difference in Length: {diff:,} characters")

    print("\n" + "-" * 60)
    print("FIRST 300 CHARACTERS (Check: Header / Navbars)")
    print("=" * 60)
    print("--- [ BeautifulSoup ] ---")
    print(bs4_result[:300])
    print("\n" + "-" * 60)
    print("--- [ Trafilatura ] ---")
    print(traf_text[:300])

    print("\n" + "=" * 60)
    print("LAST 300 CHARACTERS (Check: Footer / Copyright)")
    print("=" * 60)
    print("--- [ BeautifulSoup ] ---")
    print(bs4_result[-300:])
    print("\n--- [ Trafilatura ] ---")
    print(traf_text[-300:])


def main() -> None:
    test_files = "data/raw/pit_general_info.html"
    for file_path in [test_files]:
        if not Path(file_path).exists():
            print(f"⚠️ File not found: {file_path}")
            continue
        html_content = load_html_file(file_path)
        bs4_result = parse_with_bs4(html_content)
        traf_result = parse_with_trafilatura(html_content)
        print_comparison(bs4_result, traf_result)


if __name__ == "__main__":
    main()
