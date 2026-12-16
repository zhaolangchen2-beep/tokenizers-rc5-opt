set -eu
out=$1;shift
mkdir "$out"
for i in {0..9};do
  list=("$@")
  for ((j=0;j<$#;j++));do
    if ((i%2));then v=${list[$#-1-j]};else v=${list[j]};fi
    ./$v.bin "$i" >"$out/$i-$v"
  done
done
echo COMPLETE
