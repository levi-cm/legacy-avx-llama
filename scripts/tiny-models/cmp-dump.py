#!/usr/bin/env python3
"""Compare LLAMA_DEBUG_DUMP_DIR dumps node by node (task 050).

    LLAMA_DEBUG_DUMP_DIR=tmp/dump/ref  llama-eval-callback -m M -f prompt.txt -c 256 -t 2 -tb 2   # build A
    LLAMA_DEBUG_DUMP_DIR=tmp/dump/snb  llama-eval-callback -m M -f prompt.txt -c 256 -t 2 -tb 2   # build B
    python scripts/tiny-models/cmp-dump.py tmp/dump/ref tmp/dump/snb [more dumps ...] [--only=ffn_moe,...]  (substring of node name or op)

Prints, per node of the first dump, the relative RMS error ||a-b|| / ||a|| of every other dump and the
share of elements that differ at all. Nodes are matched by (name, op, shape, occurrence), so dumps of
runs with a different KV-cache type (a few extra/missing cast nodes) still line up; unmatched nodes are
skipped. A first non-zero row at ~1e-7 is fp32 reduction order; a jump by orders of magnitude right after
it marks the op that amplifies it (q8_0 activation quantization, MoE / indexer top-k).
"""
import sys, array, math, os
def load(d):
    rows=[]; seen={}
    for line in open(os.path.join(d,'index.txt')):
        p=line.split(); key=(p[1],p[2],tuple(p[3:7])); seen[key]=seen.get(key,0)+1
        rows.append((key+(seen[key],),p[0]))
    return rows
def data(d,seq):
    a=array.array('f'); a.frombytes(open(os.path.join(d,seq+'.f32'),'rb').read()); return a
def relerr(a,b):
    num=den=0.0; nd=0
    for x,y in zip(a,b):
        if x!=x or y!=y or math.isinf(x) or math.isinf(y):
            nd += (x!=y and not (x!=x and y!=y)); continue
        num+=(x-y)*(x-y); den+=x*x; nd+=(x!=y)
    return (math.sqrt(num/den) if den>0 else (0.0 if num==0 else float('inf'))), nd
dirs=[a for a in sys.argv[1:] if not a.startswith('--')]
only=[o for a in sys.argv[1:] if a.startswith('--only=') for o in a[7:].split(',')]
idx=[load(d) for d in dirs]
maps=[dict(i) for i in idx[1:]]
print("%-28s %-15s %9s " % ("node","op","elems") + " ".join("%-22s"%os.path.basename(d.rstrip('/'))[:22] for d in dirs[1:]))
for key,seq in idx[0]:
    if not all(key in m for m in maps): continue
    name,op=key[0],key[1]
    if only and not any(o in name or o in op for o in only): continue
    a=data(dirs[0],seq); cols=[]
    for d,m in zip(dirs[1:],maps):
        e,nd=relerr(a,data(d,m[key])); cols.append("%8.2e %6.2f%%    " % (e, 100.0*nd/max(len(a),1)))
    print("%-28s %-15s %9d " % (name[:28],op[:15],len(a)) + " ".join(cols))
