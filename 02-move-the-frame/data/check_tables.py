"""Recheck the tabulated controller and paired evidence from the release."""
from pathlib import Path
import hashlib, json, re
here=Path(__file__).resolve().parent
def read(n):
    return json.loads((here/n).read_text())

a=read('traces.json')['decompiled_checkpoints']
b=read('offsets.json')
for x,y,c in zip(a,b,[0,28,24],strict=True):
    assert x['checkpoint_sha256']==y['checkpoint_sha256']
    assert x['exact_neural_programs']==y['exact_neural_programs']=='32/32'
    n=x['total_swaps_audited']
    assert x['swap_fired_odd_count']==f'{n-c}/{n}'
    assert y['swap_fired_odd_count']==f'{n}/{n}'
    print(x['seed'],x['swap_fired_odd_count'],y['swap_fired_odd_count'],y['swap_offset_from_stmt_end_range'])
records=read('holdout.json')['records']
assert len(records)==15
for row in records:
    panel=row['fresh_holdout_99991225']
    for task in panel.values():
        u,v=task['pos_nonnull_hard'],task['addr_agg_nonnull_hard']
        key='all_queries_exact' if 'n_programs' in u else 'both_allN_exact'
        assert u[key]==v[key]
    if row['variant'] in ('spin_deltaswap','deltaproduct_2step'):
        assert panel['unseen_N12_L256']['pos_nonnull_hard']['all_queries_exact']==1
        assert panel['a21_uniform_L128']['pos_nonnull_hard']['both_allN_exact']==1
binary=read('../receipts/final_int4_223b_binary_cert.json')
lean=(here/'../lean/int4_223b_binary_cert.lean').read_text()
literal=bytes(json.loads(re.search('def rawBytes223 : List Nat := (.*)',lean)[1]))
assert len(literal)==223
for row in binary['per_seed']:
    data=(here.parent/row['binary_223b_path']).read_bytes()
    assert len(data)==223 and hashlib.sha256(data).hexdigest()==row['binary_223b_sha256']
    if row['seed']==17:
        assert data==literal
u=read('../receipts/paper2_unified_4096_1m_hidden_intervention.json')
for d in u['per_seed'].values():
    assert d['changed_reads_exact']=='4/4' and d['unchanged_reads_exact']=='8188/8188'
    ctrl=d['executed_baselines']['suffix_1m_only_deterministic']
    assert ctrl['overall_reads_exact']=='8188/8192' and ctrl['changed_reads_exact']=='0/4'
print('Event counts, filtering, packed bytes and paired controls verified.')
