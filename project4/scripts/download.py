"""Download ModelNet10_small into data/raw/<class>/<class>_<id>.off."""

import argparse

from meshnet.download import download_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    paths = download_dataset(args.out)
    print(f"{len(paths)} files in {args.out}")


if __name__ == "__main__":
    main()
