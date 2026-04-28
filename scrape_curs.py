import requests
import pandas as pd
import xml.etree.ElementTree as ET
from pathlib import Path

START_YEAR = 2020
END_YEAR = 2025
OUTPUT_FILE = "data/exchange_rates_krw.csv"


def parse_bnr_xml(xml_content):
    root = ET.fromstring(xml_content)
    rows = []

    # Parcurge toate elementele din XML
    for elem in root.iter():
        # Caută doar tag-uri care se termină în Cube și au atributul date
        if elem.tag.endswith("Cube") and "date" in elem.attrib:
            date = elem.attrib["date"]

            # Copiii acestui Cube sunt Rate-urile din ziua respectivă
            for child in elem:
                if child.tag.endswith("Rate"):
                    currency = child.attrib.get("currency")
                    multiplier = child.attrib.get("multiplier", "1")
                    value = child.text

                    if currency == "KRW" and value:
                        rows.append({
                            "Date": date,
                            "Currency": currency,
                            "Multiplier": int(multiplier),
                            "Value": float(value)
                        })

    return rows


def download_year(year):
    url = f"https://www.bnr.ro/files/xml/years/nbrfxrates{year}.xml"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    return response.content


def main():
    all_rows = []

    for year in range(START_YEAR, END_YEAR + 1):
        try:
            print(f"Descarc anul {year}...")
            xml_content = download_year(year)
            rows = parse_bnr_xml(xml_content)
            print(f"  -> gasite {len(rows)} randuri pentru KRW")
            all_rows.extend(rows)
        except Exception as e:
            print(f"Eroare la anul {year}: {e}")

    if not all_rows:
        print("Nu s-au gasit date pentru KRW.")
        return

    df = pd.DataFrame(all_rows)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"]).reset_index(drop=True)

    Path("data").mkdir(exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\nFisier salvat: {OUTPUT_FILE}")
    print(df.head())
    print(df.tail())
    print(f"Total randuri: {len(df)}")


if __name__ == "__main__":
    main()