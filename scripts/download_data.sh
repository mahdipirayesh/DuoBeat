#!/bin/bash
# Downloads the public datasets into data/ (or $DUOBEAT_DATA).
#   bash scripts/download_data.sh              PPG-DaLiA, SPC and GalaxyPPG, everything needed for testing
#   bash scripts/download_data.sh wildppg      the extra training people (20 GB)
#
#   PPG-DaLiA   UCI Machine Learning Repository 495, doi:10.24432/C53890              CC BY 4.0
#   SPC         Monash TSER archive "IEEEPPG", doi:10.5281/zenodo.3902710             CC BY 4.0
#   GalaxyPPG   doi:10.5281/zenodo.14635823                                          CC BY 4.0
#   WildPPG     https://github.com/eth-siplab/WildPPG                                 CC BY-NC-SA 4.0
set -euo pipefail
DATA=${DUOBEAT_DATA:-$(cd "$(dirname "$0")/.." && pwd)/data}

get() {  # url, file, md5 (optional)
  [ -s "$2" ] || { curl -L --fail --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"; }
  [ -z "${3:-}" ] || echo "$3  $2" | md5sum -c -
}

wildppg() {  # the authors' public share, as linked in their README
  local share=NWTuyNojU7aya1y url=https://polybox.ethz.ch/public.php/webdav/data
  mkdir -p "$DATA/WildPPG" && cd "$DATA/WildPPG"
  curl -sS --fail -u "$share:" -X PROPFIND -H "Depth: 1" "$url/" | grep -oE "<d:href>[^<]*\.mat|<d:getcontentlength>[^<]*" \
    | sed 's/<[^>]*>//; s#.*/##' | paste -d' ' - - | while read -r name size; do
      for _ in 1 2 3 4 5; do                       # continues a partial file
        [ "$(stat -c %s "$name" 2>/dev/null || wc -c < "$name" 2>/dev/null || echo 0)" -eq "$size" ] && break
        curl -sS -u "$share:" -C - --retry 3 -o "$name" "$url/$name" </dev/null || true
      done
      [ "$(wc -c < "$name")" -eq "$size" ] && echo "ok $name" || { echo "incomplete: $name, run the script again" >&2; exit 1; }
    done
}

if [ "${1:-}" = wildppg ]; then wildppg; exit; fi

mkdir -p "$DATA/PPG_DaLiA" "$DATA/IEEEPPG" "$DATA/GalaxyPPG"
get https://archive.ics.uci.edu/static/public/495/ppg+dalia.zip "$DATA/PPG_DaLiA/ppg_dalia.zip"
unzip -q -o "$DATA/PPG_DaLiA/ppg_dalia.zip" -d "$DATA/PPG_DaLiA"
unzip -q -o "$DATA/PPG_DaLiA/data.zip" -d "$DATA/PPG_DaLiA"                 # PPG_FieldStudy/S1 ... S15

Z=https://zenodo.org/api/records
get $Z/3902710/files/IEEEPPG_TRAIN.ts/content "$DATA/IEEEPPG/IEEEPPG_TRAIN.ts" 9e6a90b3ee7d58278ba4d99e542b755a
get $Z/3902710/files/IEEEPPG_TEST.ts/content "$DATA/IEEEPPG/IEEEPPG_TEST.ts" 723ba838cf50f0f07085fdc05130f094

get $Z/14635823/files/GalaxyPPG.zip/content "$DATA/GalaxyPPG/GalaxyPPG.zip" d9a48bfcd07928fb22b96dc40cf2e7d4
unzip -q -o "$DATA/GalaxyPPG/GalaxyPPG.zip" -d "$DATA/GalaxyPPG"                # Dataset/P01 ... P24
echo "Data are in $DATA. Next: python scripts/prepare_data.py"
