set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-${TMPDIR:-/tmp}/mmbench}
if [ ! -x ./bench ]; then
  echo "./bench is missing; build it as the top of bench.cpp says, with" >&2
  echo "GENIE set to a GENIE checkout at commit 19a97d4:" >&2
  echo "  g++ -O3 -DNDEBUG -std=c++14 -I\$GENIE/include bench.cpp \\" >&2
  echo "    \$GENIE/src/{matmult,genotype,storage,functions}.cpp -o bench -pthread" >&2
  exit 1
fi
mkdir -p "$OUT"
echo "n,m,k,threads,genie_ZtU_s,genie_ZW_s" > "$OUT/genie.csv"
echo "n,m,k,threads,snp_ZtU_s,snp_ZW_s,snp_ZtU_relerr,snp_ZW_relerr,genie_ZtU_relerr,genie_ZW_relerr" > "$OUT/snp.csv"
for shape in "10000 100000" "50000 50000" "200000 10000"; do
  set -- $shape; n=$1; m=$2; pre="$OUT/sim_${n}_${m}"
  [ -f "$pre.bed" ] || ./bench gen "$pre" "$n" "$m" 20261204
  for k in 10 50 100; do
    for t in 1 4; do
      ./bench run "$pre" "$n" "$m" "$k" "$t" 3 "$k" >> "$OUT/genie.csv"
      julia -t "$t" --project=.. snp.jl "$pre" "$n" "$m" "$k" 3 >> "$OUT/snp.csv"
    done
  done
done
echo done
