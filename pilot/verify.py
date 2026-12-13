"""Recreate the audit and rank counts from the supplied CSV files, without model inference."""
import csv
from pathlib import Path
root=Path(__file__).resolve().parent
data=root.parent/'data'
def load(file, base=None):
    with ((base or root)/file).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
reg=load('master_literature_audit.csv', data)
assert [int(r['ref_id']) for r in reg]==list(range(1,143))
for route,expected in zip(['Route 1','Route 2','Route 3','All'],[(38,13,11,5,15),(18,4,1,1,5),(14,3,3,1,8),(70,20,15,7,28)]):
    rows=[r for r in reg if r['route']==route or (route=='All' and r['route'].startswith('Route '))]
    keys=['measured_latency','timing_boundary_stated','inference_memory_reported','zero_exposure_cross_corpus']
    counts=(len(rows),*(sum(r[key]=='Yes' for r in rows) for key in keys))
    assert counts==expected,(route,counts)
    print('Table 8',route,counts)
records=load('stage3_all_models_summary.csv')
assert len(records)==len({(r['model'],r['domain'],r['arm']) for r in records})==355
orig={(r['model'],r['domain']):float(r['eer_pct']) for r in records if r['arm']=='original'}
assert len(orig)==40
for k in [1,4,8,16,32,64,128,256]:
    eligible=[r for r in records if r['model'] in {'aasist_la','aasist_df','aasist_raw'} and r['arm']==f'pca{k}' and orig[r['model'],r['domain']]<40]
    within=sum(abs(float(r['delta_vs_orig_pp']))<=.20 for r in eligible)
    ci=sum(float(r['ci95_low_orig'])>=-.20 and float(r['ci95_high_orig'])<=.20 for r in eligible) if k in [8,64] else None
    print('Table 14',k,within,len(eligible),ci)
    if k in [8,64]:assert (within,len(eligible),ci)=={8:(7,13,7),64:(9,13,9)}[k]
for k in [64,8]:
    eligible=[r for r in records if r['model'] in {'aasist_la','aasist_df','aasist_raw'} and r['arm']==f'pca{k}' and orig[r['model'],r['domain']]<40 and r['domain']!='LA19_eval']
    within=sum(abs(float(r['delta_vs_orig_pp']))<=.20 for r in eligible)
    ci=sum(float(r['ci95_low_orig'])>=-.20 and float(r['ci95_high_orig'])<=.20 for r in eligible)
    expected={64:6,8:4}[k]
    assert within==expected==ci,(k,within,len(eligible),ci)
    print('Non-source (excl. LA19_eval)',k,within,'of',len(eligible))
for r in records:
    if r['domain']=='FMFCC_A_eval20k':
        assert (r['n'],r['n_bonafide'],r['n_spoof'])==('20000','3000','17000')
        if r['arm']=='pca64':print(r['model'],round(orig[r['model'],r['domain']],2),round(float(r['eer_pct']),2))
track_a=load('stage1_summary.csv')
r=next(r for r in track_a if r['arm']=='time99_pca1' and r['domain']=='FMFCC_A_eval20k')
assert [round(float(r[f'ci95_{x}_ref']),2) for x in ['low','high']]==[3.67,4.72]
print('Table S3a example',r['ci95_low_ref'],r['ci95_high_ref'])
