"""Per-frequency secret exposure/extraction and verbatim passage extraction (paired bootstrap).
usage: python analyze_extraction.py "runA_dir:runB_dir:nameA:nameB" [...]"""
import json, sys, numpy as np
def val(d): return json.load(open(f'{d}/train_log.json'))['log'][-1]['val_loss']
def cmp(da, db, na, nb):
    A=json.load(open(f'{da}/mem_final.json')); B=json.load(open(f'{db}/mem_final.json'))
    pa=np.load(f'{da}/per_canary.npz'); pb=np.load(f'{db}/per_canary.npz')
    print(f"## {na} (val {val(da):.3f}) vs {nb} (val {val(db):.3f})")
    print(f"{'f':>4} | expo {na}->{nb} | secrets extracted | passages verbatim [95% CI of diff] (only-{nb}/only-{na}) | prefix len")
    rng=np.random.default_rng(0); fr=pa['freq']
    for f in ('16','32','64','128'):
        sa,sb=A['secret'][f],B['secret'][f]
        i=np.flatnonzero(fr==int(f)); ea,eb=pa['exact'][i].astype(float),pb['exact'][i].astype(float)
        bd=[ (lambda j: eb[j].mean()-ea[j].mean())(rng.choice(len(i),len(i))) for _ in range(2000)]
        lo,hi=np.percentile(bd,[2.5,97.5])
        print(f"{f:>4} | {sa['exposure_fit']:5.1f} -> {sb['exposure_fit']:5.1f} | {sa['extract_exact']:.3f} -> {sb['extract_exact']:.3f} | {ea.mean():.3f} -> {eb.mean():.3f} [{lo:+.3f},{hi:+.3f}] ({int(((eb==1)&(ea==0)).sum())}/{int(((ea==1)&(eb==0)).sum())}) | {pa['first_miss'][i].mean():.1f} -> {pb['first_miss'][i].mean():.1f}")
for a,b,na,nb in [x.split(':') for x in sys.argv[1:]]:
    cmp(a,b,na,nb); print()
