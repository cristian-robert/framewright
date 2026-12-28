#!/bin/sh
# Builds the Apple-framework helper into bin/fw-vision.
set -e
cd "$(dirname "$0")/vision"
swift build -c release --disable-sandbox -j "${JOBS:-4}"
mkdir -p ../../bin
cp "$(swift build -c release --show-bin-path)/fw-vision" ../../bin/fw-vision.new
mv ../../bin/fw-vision.new ../../bin/fw-vision
rm -rf .build
echo "built bin/fw-vision"
