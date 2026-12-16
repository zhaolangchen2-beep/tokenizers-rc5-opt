set -eu
for v in rc main main8 rc8;do
  f=$v.go
  test ! -e "$f"
  numactl --physcpubind=226 --membind=2 ./$v.hot "$f" >"$v.hotns" &
  pid=$!
  until test -e "$f.ready";do kill -0 $pid; sleep .05;done
  perf record -e cycles:u -c 700003 -o "$v.data" -p "$pid" > "$v.rec" 2>&1 &
  prof=$!
  sleep .3
  kill -0 "$prof"
  touch "$f"
  wait "$pid"
  wait "$prof"
  perf report --stdio --no-children --percent-limit 0.1 -i "$v.data" --sort symbol > "$v.perf"
  echo "$v";cat "$v.hotns";head -20 "$v.perf"|tail -8
done
