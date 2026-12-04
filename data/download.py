"""Download the three upstream benchmark files and check their paper-version hashes."""

import hashlib
from pathlib import Path
from urllib.request import urlopen


SOURCE = 'https://raw.githubusercontent.com/wubizhi/HarmoNet-NetLoad-Forecasting/b9fe99a3c683f64ba18e9cc6f68aabeeea4d55f8'
HASHES = {
    'BE_Net_load.csv': 'fd43fcac53391f2ab86f50d8fd0462a6743a2c0d750410d47bcc8e5527b5c73a',
    'BG_Net_load.csv': '3496b8d9ebc3394e2da3747f6fab1d99da204a3c629dbca4bcb736a3c8e77d4d',
    'IT_Net_load.csv': 'c3772ef7a249d9fcbdd843ee03b970053930a6f7ff5c699b50ec133c83e27ded',
}


def csv_sha256(payload):
    return hashlib.sha256(payload.replace(b'\r\n', b'\n')).hexdigest()


def main():
    folder = Path(__file__).resolve().parent / 'dataset'
    folder.mkdir(exist_ok=True)
    for name, expected in HASHES.items():
        path = folder / name
        if path.exists():
            if csv_sha256(path.read_bytes()) != expected:
                raise ValueError(f'{path} exists with a different hash; move it before downloading.')
            print(f'{name} already verified')
            continue
        with urlopen(f'{SOURCE}/{name}', timeout=60) as response:
            payload = response.read()
        if csv_sha256(payload) != expected:
            raise ValueError(f'SHA-256 mismatch for {name}')
        path.write_bytes(payload)
        print(f'{name} downloaded and verified')


if __name__ == '__main__':
    main()
