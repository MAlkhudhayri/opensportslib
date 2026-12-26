"""How well do PFF event timestamps localise a header?

PFF marks the possession event; the skeleton rule and the human annotator mark
the contact. If the two conventions differ by a systematic offset, PFF labels
can still train a spotter after correction. If the spread is wide, they can
only supervise at a loose tolerance.
"""
import json
from collections import defaultdict
from datetime import datetime, timezone
import numpy as np

GAR = "/ibex/user/alkhudmk/sngar-frames"
PSEUDO = "/ibex/user/alkhudmk/fwc2022/headers_annotations.json"
HUMAN = "/home/alkhudmk/ai4sports_semester2/pixels_vs_positions/headers_data/FWC2022-final-224p-Milli-OpenSportsLib.json"

utc_ms = lambda s: int(round(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp()*1000))

def sngar():
    out = defaultdict(lambda: defaultdict(list))
    for sp in ("train","valid","test"):
        for e in json.load(open(f"{GAR}/annotations_{sp}.json"))["data"]:
            if e["labels"]["action"]["label"]=="HEADER":
                m=e["metadata"]; out[m["game_id"]][int(str(m["game_time"]).split(" - ")[0])].append(m["position_ms"])
    return {g:{p:np.sort(np.array(v,np.int64)) for p,v in d.items()} for g,d in out.items()}

rule = {g["id"]: np.sort(np.array([utc_ms(e["timestamp_utc"]) for e in g["events"] if e["label"]=="header"],np.int64))
        for g in json.load(open(PSEUDO))["data"]}
S = sngar()
cw = json.load(open("crosswalk2.json"))

def gaps(s, f, off):
    k=np.clip(np.searchsorted(f,s+off),1,len(f)-1)
    a,b=f[k]-(s+off), f[k-1]-(s+off)
    return np.where(np.abs(a)<np.abs(b),a,b)

allg=[]
for sg,info in cw.items():
    f=rule[info["fwc"]]
    for p,off in info["offsets_ms"].items():
        g=gaps(S[sg][int(p)], f, off)
        allg.append(g[np.abs(g)<=2000])
allg=np.concatenate(allg)
print(f"PFF header vs nearest rule detection, {len(allg)} pairs within 2 s")
print(f"  median {np.median(allg):+.0f} ms   mean {allg.mean():+.0f} ms   sd {allg.std():.0f} ms")
for t in (40,100,200,500,1000):
    print(f"  within +-{t:>4} ms: {100*(np.abs(allg)<=t).mean():5.1f}%")
print(f"  IQR: {np.percentile(allg,25):+.0f} to {np.percentile(allg,75):+.0f} ms")

# same against the human labels on the final
g=json.load(open(HUMAN))["data"][0]
v0=utc_ms(next(i for i in g["inputs"] if i["type"]=="video")["UTC_time_start"])
hum=np.sort(np.array([v0+e["position_ms"] for e in g["events"] if e["label"]=="Header"],np.int64))
info=cw["10517"]; hh=[]
for p,off in info["offsets_ms"].items():
    gg=gaps(S["10517"][int(p)],hum,off); hh.append(gg[np.abs(gg)<=2000])
hh=np.concatenate(hh)
print(f"\nPFF header vs nearest HUMAN label on the final, {len(hh)} pairs")
print(f"  median {np.median(hh):+.0f} ms   sd {hh.std():.0f} ms")
for t in (40,100,200,500):
    print(f"  within +-{t:>4} ms: {100*(np.abs(hh)<=t).mean():5.1f}%")

# how many rule detections have NO PFF header -> precision of the candidate set
tot_f=tot_un=0
for sg,info in cw.items():
    f=rule[info["fwc"]]; matched=np.zeros(len(f),bool)
    for p,off in info["offsets_ms"].items():
        s=S[sg][int(p)]+off
        k=np.clip(np.searchsorted(f,s),1,len(f)-1)
        for kk in (k,k-1):
            d=np.abs(f[kk]-s); matched[kk[d<=500]]=True
    tot_f+=len(f); tot_un+=int((~matched).sum())
print(f"\nrule detections across 64 games: {tot_f}")
print(f"  with no PFF header within 500 ms: {tot_un} ({100*tot_un/tot_f:.1f}%)")
print(f"  implied candidate-set precision vs PFF: {100*(1-tot_un/tot_f):.1f}%")
