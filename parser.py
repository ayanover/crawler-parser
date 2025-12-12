#!/usr/bin/env python3
"""
Otodom HTML to CSV Converter - ML Enhanced Version
Extracts comprehensive property features for machine learning price prediction
"""

import json
import re
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter


def extract_next_data(html_content: str) -> Optional[Dict]:
    """Extract JSON data from the __NEXT_DATA__ script tag"""
    pattern = r'<script id="__NEXT_DATA__" type="application/json"[^>]*>(.*?)</script>'
    match = re.search(pattern, html_content, re.DOTALL)

    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON: {e}")
            return None
    return None


def safe_get(data: Dict, *keys, default=None):
    """Safely navigate nested dictionary"""
    for key in keys:
        if isinstance(data, dict):
            data = data.get(key, {})
        else:
            return default
    return data if data != {} else default


def extract_array_value(value, index=0):
    """Extract value from array or return as-is"""
    if value and isinstance(value, list) and len(value) > 0:
        return value[index] if value[index] is not None else ''
    return value if value is not None else ''


def extract_listing_data(html_file: Path) -> Tuple[Optional[Dict], Optional[str]]:
    """
    Extract comprehensive listing data for ML
    Returns: (listing_dict, error_reason) or (None, error_reason)
    """
    try:
        with open(html_file, 'r', encoding='utf-8') as f:
            html_content = f.read()

        data = extract_next_data(html_content)
        if not data:
            return None, "no_next_data"

        ad = safe_get(data, 'props', 'pageProps', 'ad', default={})
        if not ad or not isinstance(ad, dict):
            return None, "no_ad_data"

        target = ad.get('target', {}) or {}
        property_data = ad.get('property', {}) or {}
        building = property_data.get('buildingProperties', {}) or {}
        properties = property_data.get('properties', {}) or {}
        location = ad.get('location', {}) or {}
        coords = location.get('coordinates') if location else None

        # Price - skip if missing
        price = target.get('Price', '')
        if not price:
            return None, "no_price"

        # Basic features
        listing = {
            # Core features
            'price': price,
            'area': target.get('Area', ''),
            'rooms': extract_array_value(target.get('Rooms_num')),
            'floor': extract_array_value(target.get('Floor_no')),

            # Building characteristics (critical for ML)
            'building_year': building.get('year', ''),
            'building_type': building.get('type', ''),  # BLOCK, APARTMENT_BUILDING, etc.
            'building_material': building.get('material', ''),  # CONCRETE_PLATE, BRICK, etc.
            'building_floors': building.get('numberOfFloors', ''),
            'heating_type': building.get('heating', ''),  # URBAN, GAS, etc.
            'windows_type': ','.join(building.get('windows', [])) if building.get('windows') else '',

            # Property characteristics
            'condition': property_data.get('condition', ''),  # READY_TO_USE, NEW, etc.
            'ownership': property_data.get('ownership', ''),  # FULL_OWNERSHIP, etc.
            'property_type': property_data.get('type', ''),  # FLAT, HOUSE, etc.
            'floor_type': properties.get('floor', ''),  # FLOOR_2, GROUND_FLOOR, etc.

            # Additional costs
            'rent_cost': safe_get(property_data, 'rent', 'value', default=''),

            # Equipment & amenities (binary features)
            'has_dishwasher': int('dishwasher' in properties.get('equipment', [])),
            'has_fridge': int('fridge' in properties.get('equipment', [])),
            'has_stove': int('stove' in properties.get('equipment', [])),
            'has_oven': int('oven' in properties.get('equipment', [])),
            'has_basement': int('basement' in properties.get('areas', [])),
            'has_balcony': int('balcony' in properties.get('areas', [])),
            'has_terrace': int('terrace' in properties.get('areas', [])),
            'has_garden': int('garden' in properties.get('areas', [])),
            'has_parking': int(len(properties.get('parking', [])) > 0),
            'has_elevator': int('LIFT' in building.get('conveniences', [])),
            'has_security': int('ENTRYPHONE' in building.get('security', []) or
                                'MONITORING' in building.get('security', []) or
                                'ALARM_SYSTEM' in building.get('security', [])),

            # Location
            'city': target.get('City', ''),
            'district': '',
            'lat': coords.get('latitude', '') if coords else '',
            'lon': coords.get('longitude', '') if coords else '',

            # Metadata
            'date_created': ad.get('createdAt', '').split('T')[0] if ad.get('createdAt') else '',
            'url': ad.get('url', ''),
            'ad_id': ad.get('id', ''),
        }

        # Extract district
        address = location.get('address') if location else None
        district = address.get('district') if address else None
        listing['district'] = district.get('name', '') if district else ''

        # Replace empty values with NaN
        for key in listing:
            if listing[key] == '' or listing[key] is None:
                listing[key] = 'NaN'

        return listing, None

    except Exception as e:
        return None, f"exception: {str(e)[:50]}"


def process_directory(input_dir: str, output_csv: str, output_urls: str):
    """
    Process all HTML files in directory and create CSV + URLs file
    """
    input_path = Path(input_dir)

    if not input_path.exists():
        print(f"Error: Directory {input_dir} does not exist")
        return

    html_files = list(input_path.glob('*.html'))

    if not html_files:
        print(f"No HTML files found in {input_dir}")
        return

    print(f"Found {len(html_files)} HTML files to process")
    print("=" * 80)

    # Define comprehensive CSV columns
    columns = [
        # Core features
        'price', 'area', 'rooms', 'floor',
        # Building characteristics
        'building_year', 'building_type', 'building_material', 'building_floors',
        'heating_type', 'windows_type',
        # Property characteristics
        'condition', 'ownership', 'property_type', 'floor_type', 'rent_cost',
        # Equipment & amenities (binary)
        'has_dishwasher', 'has_fridge', 'has_stove', 'has_oven',
        'has_basement', 'has_balcony', 'has_terrace', 'has_garden',
        'has_parking', 'has_elevator', 'has_security',
        # Location
        'city', 'district', 'lat', 'lon',
        # Metadata
        'date_created', 'url', 'ad_id'
    ]

    listings = []
    urls = []
    successful = 0
    failed = 0
    failure_reasons = {}

    # Process each file
    for i, html_file in enumerate(html_files, 1):
        print(f"[{i}/{len(html_files)}] Processing: {html_file.name}")
        listing_data, error_reason = extract_listing_data(html_file)

        if listing_data:
            listings.append(listing_data)
            if listing_data['url'] != 'NaN':
                urls.append(listing_data['url'])
            successful += 1
        else:
            failed += 1
            failure_reasons[error_reason] = failure_reasons.get(error_reason, 0) + 1

    print("=" * 80)

    if not listings:
        print("❌ No listings extracted!")
        print("\nFailure reasons:")
        for reason, count in sorted(failure_reasons.items(), key=lambda x: x[1], reverse=True):
            print(f"  • {reason}: {count}")
        return

    # Write CSV
    print(f"\n✓ Writing {len(listings)} listings to {output_csv}")
    with open(output_csv, 'w', newline='', encoding='utf-8-sig') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=columns)
        writer.writeheader()
        writer.writerows(listings)

    print(f"✓ Successfully created {output_csv}")

    # Write URLs file
    print(f"✓ Writing {len(urls)} URLs to {output_urls}")
    with open(output_urls, 'w', encoding='utf-8') as urlfile:
        urlfile.write('\n'.join(urls))

    print(f"✓ Successfully created {output_urls}")

    print(f"✓ Total listings extracted: {successful}")
    if failed > 0:
        print(f"⚠ Failed to extract: {failed}")
        print("\nFailure breakdown:")
        for reason, count in sorted(failure_reasons.items(), key=lambda x: x[1], reverse=True):
            print(f"  • {reason}: {count} ({count * 100 // len(html_files)}%)")

    # Print ML-relevant statistics
    print("\n" + "=" * 80)
    print("ML FEATURE STATISTICS")
    print("=" * 80)

    print_stats(listings, 'price', 'Price (PLN)')
    print_stats(listings, 'area', 'Area (m²)')
    print_stats(listings, 'rooms', 'Rooms')
    print_stats(listings, 'building_year', 'Building Year')

    # Price per m² (derived feature)
    price_per_m2 = []
    for l in listings:
        if l.get('price') != 'NaN' and l.get('area') != 'NaN':
            try:
                p = float(str(l['price']).replace(',', ''))
                a = float(str(l['area']).replace(',', ''))
                if a > 0:
                    price_per_m2.append(p / a)
            except:
                pass

    if price_per_m2:
        print(f"Price/m²: {min(price_per_m2):,.0f} - {max(price_per_m2):,.0f} PLN "
              f"(avg: {sum(price_per_m2) / len(price_per_m2):,.0f})")

    # Categorical features distribution
    print("\nCategorical Features Distribution:")
    print_categorical_stats(listings, 'building_type', 'Building Type')
    print_categorical_stats(listings, 'condition', 'Condition')
    print_categorical_stats(listings, 'heating_type', 'Heating')

    # Binary features
    binary_features = [k for k in columns if k.startswith('has_')]
    print("\nAmenities (% of listings):")
    for feature in binary_features:
        count = sum(1 for l in listings if l.get(feature) == 1)
        pct = count * 100 // len(listings) if len(listings) > 0 else 0
        print(f"  • {feature.replace('has_', '').replace('_', ' ').title()}: {pct}%")

    # Data completeness
    print("\nData Completeness:")
    for col in ['building_year', 'building_type', 'condition', 'lat', 'lon']:
        count = sum(1 for l in listings if l.get(col) != 'NaN')
        pct = count * 100 // len(listings) if len(listings) > 0 else 0
        print(f"  • {col}: {count}/{len(listings)} ({pct}%)")

    print("=" * 80)


def print_stats(listings: List[Dict], key: str, label: str):
    """Print statistics for numeric field"""
    values = []
    for l in listings:
        val = l.get(key)
        if val != 'NaN' and val != '':
            try:
                values.append(float(str(val).replace(',', '')))
            except:
                pass

    if values:
        print(f"{label}: {min(values):,.0f} - {max(values):,.0f} "
              f"(avg: {sum(values) / len(values):,.0f}) "
              f"[{len(values)}/{len(listings)} complete]")


def print_categorical_stats(listings: List[Dict], key: str, label: str, top_n: int = 5):
    """Print distribution of categorical field"""
    counter = Counter(l.get(key) for l in listings if l.get(key) != 'NaN')
    if counter:
        print(f"  {label}:")
        for value, count in counter.most_common(top_n):
            pct = count * 100 // len(listings)
            print(f"    • {value}: {count} ({pct}%)")


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("Otodom HTML to CSV Converter - ML Enhanced")
        print("=" * 80)
        print("\nUsage:")
        print("  python otodom_parser_ml.py <input_directory> [output_csv] [output_urls]")
        print("\nExamples:")
        print("  python otodom_parser_ml.py ./listings/")
        print("  python otodom_parser_ml.py ./listings/ data.csv urls.txt")
        print("=" * 80)
        sys.exit(1)

    input_path = sys.argv[1]
    output_csv = sys.argv[2] if len(sys.argv) > 2 else "listings_ml.csv"
    output_urls = sys.argv[3] if len(sys.argv) > 3 else "listings_urls.txt"

    if not os.path.isdir(input_path):
        print(f" Error: {input_path} is not a directory")
        sys.exit(1)

    print(f" Processing directory: {input_path}")
    print(f" Output CSV: {output_csv}")
    print(f" Output URLs: {output_urls}\n")

    process_directory(input_path, output_csv, output_urls)


if __name__ == '__main__':
    main()