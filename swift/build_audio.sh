#!/bin/sh
# Builds the Apple audio helper into bin/fw-audio.
set -e
cd "$(dirname "$0")/audio"
swift build -c release --disable-sandbox -j "${JOBS:-4}"
mkdir -p ../../bin
cp "$(swift build -c release --show-bin-path)/fw-audio" ../../bin/fw-audio.new
mv ../../bin/fw-audio.new ../../bin/fw-audio
rm -rf .build
echo "built bin/fw-audio"
