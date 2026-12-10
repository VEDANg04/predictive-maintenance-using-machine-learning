"""Download the CWRU 12 kHz drive-end files used by this benchmark."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FILE_IDS = (97, 98, 99, 100, 105, 106, 107, 108, 118, 119, 120, 121, 130, 131, 132, 133)
BASE_URL = "https://engineering.case.edu/sites/default/files/{file_id}.mat"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "raw" / "cwru")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    def download(file_id: int) -> str:
        target = args.output_dir / f"{file_id}.mat"
        if target.exists() and target.stat().st_size > 100_000:
            return f"Already present: {target.name}"
        url = BASE_URL.format(file_id=file_id)
        try:
            with urlopen(url, timeout=60) as response, target.open("wb") as output:
                output.write(response.read())
        except Exception:
            target.unlink(missing_ok=True)
            raise
        if target.stat().st_size < 100_000:
            target.unlink(missing_ok=True)
            raise RuntimeError(f"Download for {file_id}.mat was unexpectedly small.")
        return f"Downloaded {file_id}.mat"

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(download, file_id) for file_id in FILE_IDS]
        for future in as_completed(futures):
            print(future.result())
    print(f"CWRU files are in: {args.output_dir}")


if __name__ == "__main__":
    main()
