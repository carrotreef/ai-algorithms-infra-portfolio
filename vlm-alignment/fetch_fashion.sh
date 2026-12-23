#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base="https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion"
mkdir -p .data
for f in t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz; do
  curl --fail --location --silent --show-error --retry 2 "$base/$f" -o ".data/$f.partial"
  mv ".data/$f.partial" ".data/$f"
done
(cd .data && printf '%s\n' 'bef4ecab320f06d8554ea6380940ec79  t10k-images-idx3-ubyte.gz' 'bb300cfdad3c16e7a12a480ee83cd310  t10k-labels-idx1-ubyte.gz' | md5sum -c -)
