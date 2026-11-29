"""Download only RCMS1SIM EASE2 .nc files from the ECCC 2026 directory.

Requires public directory access from the machine executing this script. No ZIPs,
subdirectories, HTML, or other formats are downloaded. Dry-run first by default.
"""
import argparse
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import urljoin, urlparse, unquote
from urllib.request import Request, urlopen

BASE_URL = 'https://crd-data-donnees-rdc.ec.gc.ca/CPS/products/RCMS1SIM/RCMS1SIM_6250m_EASE2/2026/'
NAME = re.compile(r'^RCMS1SIM_(2026\d{4})_(\d{8})_EASE2_v1\.0\.nc$')


class AnchorParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href')
            if href:
                self.hrefs.append(href)


def list_nc_links(html, base_url=BASE_URL, start=None, end=None):
    parser = AnchorParser()
    parser.feed(html)
    results = {}
    root = urlparse(base_url)
    for href in parser.hrefs:
        url = urljoin(base_url, href)
        p = urlparse(url)
        filename = Path(unquote(p.path)).name
        match = NAME.fullmatch(filename)
        if not match or p.netloc != root.netloc or not p.path.startswith(root.path):
            continue
        initial, last = match.groups()
        try:
            datetime.strptime(initial, '%Y%m%d')
            datetime.strptime(last, '%Y%m%d')
        except ValueError:
            continue
        if (start and initial < start) or (end and initial > end):
            continue
        results[filename] = url
    return sorted(results.items())


def fetch_directory(url=BASE_URL, timeout=25):
    req = Request(url, headers={'User-Agent':'Mozilla/5.0 (academic research)'})
    with urlopen(req, timeout=timeout) as response:
        return response.read().decode('utf-8', errors='replace')


def download_file(url, destination, timeout=120):
    """Stream safely to a .part file and replace target only on completion."""
    import shutil
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + '.part')
    req = Request(url, headers={'User-Agent':'Mozilla/5.0 (academic research)'})
    try:
        with urlopen(req, timeout=timeout) as response, tmp.open('wb') as out:
            shutil.copyfileobj(response, out, length=1024*1024)
        if tmp.stat().st_size == 0:
            raise ValueError(f'Empty download: {url}')
        tmp.replace(destination)
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description='Find/download ONLY ECCC 6.25km EASE2 .nc files')
    ap.add_argument('--url', default=BASE_URL)
    ap.add_argument('--out', default='data/raw')
    ap.add_argument('--from-date', dest='start', help='Inclusive observation start date: YYYYMMDD')
    ap.add_argument('--to-date', dest='end', help='Inclusive observation start date: YYYYMMDD')
    ap.add_argument('--limit', type=int, default=10, help='Maximum selected files, default 10')
    ap.add_argument('--download', action='store_true', help='Without this flag, list only (safe dry run)')
    args = ap.parse_args(argv)
    if args.limit < 1:
        ap.error('--limit must be >= 1')
    for field in (args.start, args.end):
        if field:
            try:
                datetime.strptime(field, '%Y%m%d')
            except ValueError:
                ap.error('Dates must be valid YYYYMMDD')
    try:
        entries = list_nc_links(fetch_directory(args.url), args.url, args.start, args.end)
    except Exception as exc:
        ap.exit(2, f'Cannot access ECCC directory: {exc}\nDownload from another network or use already downloaded .nc files.\n')
    selection = entries[:args.limit]
    print(f'Found {len(entries)} matching .nc files; selected {len(selection)}.')
    for fname, url in selection:
        output = Path(args.out) / fname
        if output.exists() and output.stat().st_size:
            print('SKIP exists:', fname)
        elif args.download:
            print('GET:', fname, flush=True)
            download_file(url, output)
            print('SAVED:', output)
        else:
            print('DRY RUN:', fname, url)
    if not args.download:
        print('To download the selected files, add --download')


if __name__ == '__main__':
    main()
