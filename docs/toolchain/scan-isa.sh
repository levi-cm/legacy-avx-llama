#!/usr/bin/env bash
# scan-isa.sh -- report x86-64 instructions that a Sandy Bridge (SNB) CPU cannot execute.
#
# Sandy Bridge has: SSE4.2, AVX (256-bit float only), AES-NI, POPCNT.
# It lacks: AVX2, FMA, F16C, AVX-512, BMI1, BMI2, LZCNT/TZCNT, MOVBE.
#
# usage: scan-isa.sh FILE [FILE ...]      (executables, shared objects, .o files)
# exit:  0 = clean, 1 = unsupported instruction(s) found, 2 = usage/tool error
#
# Per file it prints the instruction count, the number of unsupported
# instructions, and a count per mnemonic with one example address.
set -uo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 FILE [FILE...]" >&2
    exit 2
fi
command -v objdump >/dev/null 2>&1 || { echo "scan-isa: objdump not found" >&2; exit 2; }

overall=0
for f in "$@"; do
    if [ ! -r "$f" ]; then
        echo "scan-isa: cannot read $f" >&2
        overall=2
        continue
    fi

    # objdump piped straight into awk: no temp files, no grep/find binaries.
    out=$(
        objdump -d --no-show-raw-insn -- "$f" 2>/dev/null | awk '
        /^[[:space:]]*[0-9a-f]+:/ {
            line = $0
            sub(/^[[:space:]]+/, "", line)          # leading blanks
            if (line !~ /^[0-9a-f]+:/) next
            addr = line; sub(/:.*$/, "", addr)
            insn = line; sub(/^[0-9a-f]+:[[:space:]]*/, "", insn)
            sub(/[[:space:]]+#.*$/, "", insn)        # trailing objdump comment
            if (insn == "") next

            nw = split(insn, w, /[[:space:]]+/)
            i = 1; m = w[1]; evex = 0
            while (i < nw && m ~ /^(lock|rep|repz|repnz|repe|repne|bnd|notrack|data16|addr32|cs|ds|es|fs|gs|ss|xacquire|xrelease|rex|rex\.W|\{evex\}|\{vex\})$/) {
                if (m == "{evex}") evex = 1
                i++; m = w[i]
            }
            if (m == "" || m ~ /^\./) next
            tot++
            ops = ""
            for (j = i + 1; j <= nw; j++) ops = ops " " w[j]

            cat = ""
            if (evex || ops ~ /%zmm/ || ops ~ /%k[0-7]([^0-9]|$)/ || ops ~ /\{evex\}/ || ops ~ /\{z\}/) {
                cat = "avx512"
            } else if (m ~ /^(vpermilps|vpermilpd|vperm2f128|vtestps|vtestpd|vptest)$/) {
                cat = ""                                  # AVX1 float: fine on SNB
            } else if (m ~ /^vp/ || m ~ /^(vinserti128|vextracti128|vperm2i128)$/) {
                if (ops ~ /%ymm/)     cat = "avx2_int256" # 256-bit packed integer = AVX2
                else if (m ~ /^(vpgather|vpbroadcast[bdwq]|vpermq|vpermd|vpermps|vpblendd|vpsllv|vpsrlv|vpsravd|vpmaskmov)/)
                                      cat = "avx2_int128" # AVX2 even with xmm operands
                else if (m ~ /^(vperm2i128|vinserti128|vextracti128|vpgather)/) cat = "avx2_misc"
            }
            if (cat == "" && m ~ /^vpgather/)            cat = "avx2_gather"
            if (cat == "") if (m ~ /^vfn?m(add|sub)/)    cat = "fma"
            if (cat == "" && m ~ /^vcvt(ph2ps|ps2ph)/)   cat = "f16c"
            if (cat == "" && m ~ /^(andn|bextr|bzhi|blsi|blsmsk|blsr)$/) cat = "bmi1"
            if (cat == "" && m ~ /^(pdep|pext|shlx|shrx|sarx|mulx|rorx)$/) cat = "bmi2"
            if (cat == "" && m ~ /^(tzcnt|lzcnt)$/)      cat = "abm"
            if (cat == "" && m == "movbe")               cat = "movbe"

            if (cat != "") {
                bad++
                cnt[m]++
                catof[m] = cat
                if (!(m in ex)) ex[m] = addr
            }
        }
        END {
            printf "INS %d\nBAD %d\n", tot, bad + 0
            for (k in cnt) printf "MN %d %s %s %s\n", cnt[k], catof[k], k, ex[k]
        }'
    )
    rc=$?
    if [ $rc -ne 0 ]; then
        echo "scan-isa: objdump/awk failed on $f (rc=$rc)" >&2
        overall=2
        continue
    fi

    ins=$(printf '%s\n' "$out" | awk '$1=="INS"{print $2}')
    bad=$(printf '%s\n' "$out" | awk '$1=="BAD"{print $2}')

    printf '== %s ==\n' "$f"
    printf '   instructions scanned : %s\n' "${ins:-0}"
    printf '   unsupported for SNB  : %s\n' "${bad:-0}"

    if [ "${bad:-0}" != "0" ]; then
        printf '   %7s  %-13s %-18s %s\n' count category mnemonic "first at"
        printf '%s\n' "$out" | awk '$1=="MN"' | sort -k2,2nr | head -50 | \
        while read -r _ c cat mn exa; do
            printf '   %7s  %-13s %-18s %s\n' "$c" "$cat" "$mn" "$exa"
        done
        overall=1
    fi
done

echo
if [ $overall -eq 0 ]; then
    echo "RESULT: clean - no Sandy-Bridge-incompatible instruction found"
else
    echo "RESULT: FAIL - Sandy-Bridge-incompatible instructions found (exit $overall)"
fi
exit $overall
