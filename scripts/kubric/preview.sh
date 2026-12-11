#!/usr/bin/env bash
# Stitch a scene's variants side by side into a looping preview mp4: reappear | vanish | empty
# Frames where the object is fully hidden are tagged HIDDEN.
# usage: scripts/kubric/preview.sh out/occlusion_sample [fps]  -> out/occlusion_sample/preview.mp4
set -euo pipefail
D="$1"; FPS="${2:-12}"
read -r H0 H1 < <(python3 -c "
import json; h = json.load(open('$D/reappear/meta.json'))['hidden_frames'] or [0, -1]
print(h[0] - 1, h[1] - 1)")  # 0-based for ffmpeg's n
inputs=(); filters=""; i=0
for v in reappear vanish empty; do
  inputs+=(-framerate "$FPS" -i "$D/$v/rgba_%05d.png")
  filters+="[$i:v]format=rgb24,scale=320:320:flags=neighbor,"
  filters+="drawtext=text='$v':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55,"
  filters+="drawtext=text='%{eif\:n+1\:d}':x=w-tw-8:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.55,"
  filters+="drawtext=text='HIDDEN':x=(w-tw)/2:y=h-30:fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.55:enable='between(n,$H0,$H1)'[v$i];"
  i=$((i+1))
done
ffmpeg -y -loglevel error "${inputs[@]}" \
  -filter_complex "${filters}[v0][v1][v2]hstack=inputs=3[out]" \
  -map "[out]" -c:v libx264 -pix_fmt yuv420p "$D/preview.mp4"
echo "$D/preview.mp4"
