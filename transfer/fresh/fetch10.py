"""Acquire the complete published archives and their checksums."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ASSETS = 'XLM ETC FIL AAVE SUI INJ OP ARB'.split()
MONTHS = ['2024-10', '2024-11', '2024-12']
MARKETS = {'spot':'spot', 'um':'futures/um'}
URLS = {f'{m}-{a}-{t}.zip':f'https://data.binance.vision/data/{path}/monthly/klines/{a}USDT/1m/{a}USDT-1m-{t}.zip'
        for m,path in MARKETS.items() for a in ASSETS for t in MONTHS}
PIN = HERE / 'sources10.json'


def demand(ok, tag):
    if not ok:
        raise ValueError(tag)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(name, data):
    (HERE / name).write_bytes((json.dumps(data, indent=2, sort_keys=True)+'\n').encode())


def load(path, url, cap):
    if path.exists():
        return path.read_bytes()
    with urlopen(url, timeout=55) as f:
        b = f.read(cap + 1)
    demand(len(b) <= cap, url)
    return b


def acquire(filename):
    path = HERE / filename
    checksum = HERE / (filename + '.CHECKSUM')
    url = URLS[filename]
    for attempt in range(4):
        try:
            receipt = load(checksum, url + '.CHECKSUM', 300)
            digest, raw = receipt.decode('ascii').strip().split()
            demand(len(digest) == 64 and raw == url.split('/')[-1], url + ' invalid receipt')
            b = load(path, url, 4_000_000)
            demand(sha(b) == digest, url + ' checksum mismatch')
            if not checksum.exists():
                checksum.write_bytes(receipt)
            if not path.exists():
                path.write_bytes(b)
            return dict(url=url, sha256=digest, bytes=len(b), checksum_sha256=sha(receipt))
        except Exception as err:
            print(filename, attempt, repr(err), flush=True)
            time.sleep(attempt+1)
    raise RuntimeError('Unable to fetch ' + filename)


def fetch(offline=False):
    if offline:
        demand(PIN.exists(), PIN)
        expected = json.loads(PIN.read_bytes())
        demand(URLS.keys() == expected.keys(), 'Bad source list')
        for name, entry in expected.items():
            demand(entry['url'] == URLS[name] and
                   sha((HERE/name).read_bytes()) == entry['sha256'], name)
    else:
        with ThreadPoolExecutor(8) as pool:
            expected = dict(zip(URLS, pool.map(acquire, URLS)))
        if PIN.exists():
            demand(expected == json.loads(PIN.read_bytes()), 'Source data changed')
        else:
            save(PIN.name, expected)
    print('Verified', len(expected), 'archives', sum(a['bytes'] for a in expected.values()), 'bytes')


if __name__ == '__main__':
    fetch()
