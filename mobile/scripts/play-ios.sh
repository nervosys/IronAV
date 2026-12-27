#!/usr/bin/env bash
# Opens a clip in the app on an iPhone simulator, and checks that its pictures are on the screen and move.
#   play-ios.sh IronAV.app OUTPUT_FOLDER
set -euo pipefail
app=$1
out=$2
id=com.nervosys.ironav
mkdir -p "$out"

# A white square crossing a magenta ground, with B pictures and sound.
ffmpeg -v error -y -f lavfi -i "color=0xC020C0:s=640x360:r=30:d=120" -f lavfi -i "color=white:s=80x80:r=30:d=120" \
  -f lavfi -i "sine=frequency=440:duration=120" -filter_complex "[0][1]overlay=x='mod(t*60,560)':y=140:shortest=1" \
  -map 2:a -c:v libx264 -bf 2 -pix_fmt yuv420p -c:a aac "$out/clip.mp4"

phone=$(xcrun simctl list devices available --json | python3 -c '
import json, sys
runtimes = json.load(sys.stdin)["devices"]
print([d["udid"] for r in sorted(runtimes) if "iOS" in r for d in runtimes[r] if d["name"].startswith("iPhone")][-1])')
xcrun simctl bootstatus "$phone" -b
trap 'xcrun simctl spawn "$phone" log show --last 10m --style compact --predicate "process == \"IronAV\"" > "$out/log.txt" 2>&1 || true; xcrun simctl shutdown "$phone" || true' EXIT
xcrun simctl install "$phone" "$app"
xcrun simctl launch "$phone" "$id"
sleep 10
xcrun simctl io "$phone" screenshot "$out/start.png"

documents=$(xcrun simctl get_app_container "$phone" "$id" data)/Documents
mkdir -p "$documents"
cp "$out/clip.mp4" "$documents/"
xcrun simctl openurl "$phone" "file://$documents/clip.mp4"
# A busy Mac has taken half a minute to compile the shaders.
for _ in $(seq 60); do
  xcrun simctl spawn "$phone" log show --last 10m --style compact --predicate 'eventMessage BEGINSWITH "IronAV: "' > "$out/decoder.txt" || true
  if grep -q "video decoder" "$out/decoder.txt"; then break; fi
  sleep 3
done
cat "$out/decoder.txt"
# until the controls have gone
sleep 6
xcrun simctl io "$phone" screenshot "$out/first.png"
sleep 2
xcrun simctl io "$phone" screenshot "$out/second.png"

for shot in first second; do
  ffmpeg -v error -y -i "$out/$shot.png" -vf scale=200:-2 -f rawvideo -pix_fmt rgb24 "$out/$shot.rgb"
done
python3 - "$out" <<'PY'
import sys

def look(name):
    data = open(f"{sys.argv[1]}/{name}.rgb", "rb").read()
    ground, square = 0, []
    for i in range(0, len(data), 3):
        r, g, b = data[i:i + 3]
        ground += abs(r - 0xC0) < 40 and g < 80 and abs(b - 0xC0) < 40
        # the white next to the magenta: the app's own text is on black
        if min(r, g, b) > 230 and 600 * 10 < i < len(data) - 600 * 10:
            square.append(i // 3 % 200)
    share = ground / (len(data) // 3)
    at = sum(square) / len(square) if square else None
    print(f"{name}: {share:.1%} of the screen is the clip's ground, square at {at}")
    return share, at

(a, x), (b, y) = look("first"), look("second")
assert min(a, b) > 0.1, "the clip is not on the screen"
assert x is not None and y is not None and abs(x - y) > 2, "the picture does not move"
PY
rm "$out"/*.rgb

grep -q "video decoder videotoolbox" "$out/decoder.txt"
# UIKit only logs this today
wrong=$(xcrun simctl spawn "$phone" log show --last 10m --style compact --predicate 'process == "IronAV" AND eventMessage CONTAINS "off the main thread"')
if grep "off the main thread" <<< "$wrong"; then
  echo "the app touches a view's layer off the main thread"
  exit 1
fi
