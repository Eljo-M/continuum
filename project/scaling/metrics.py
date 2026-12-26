"""Pure Python accounting for every predeclared route, interval and gate."""
from data import DOMAINS, check

ROUTES = ['cpu','dense','packed','dense_graph','packed_graph']
PAIRS = [('packed_graph','dense_graph'), ('packed_graph','packed'),
         ('packed_graph','cpu'), ('packed','dense')]


def orders():
    first = [[ROUTES[(i+j)%5] for j in (0,1,4,2,3)] for i in range(5)]
    return first+[row[::-1] for row in first]


def quality(rows,baselines):
    result = {}
    for i,name in enumerate(DOMAINS):
        entry = rows[name]
        check(type(entry['correct']) is int and 0<=entry['correct']<=4096 and
              entry['bits']>=0 and entry['bits']<10**7,'quality extent')
        novel = baselines[name]['novel_context']
        check(0<=entry['novel_correct']<=novel and
              0<=entry['correct']-entry['novel_correct']<=4096-novel and
              0<=entry['novel_bits']<=entry['bits'], 'unseen context stratum')
        result[name] = dict(bpc=entry['bits']/4096, accuracy=entry['correct']/4096,
                            unseen_bpc=entry['novel_bits']/novel,
                            unseen_accuracy=entry['novel_correct']/novel,
                            gain_over_unigram=baselines[name]['unigram_bpc']-entry['bits']/4096)
    return result


def rate(windows,batch):
    return sum(w['queries'] for w in windows)*batch*1e9/sum(w['ns'] for w in windows)


def route_stats(record, batch, route, tolerance):
    windows = record['windows']
    hist = record['latency_ns_counts']
    check(len(windows)==10 and len(hist)>=1,'missing work')
    for index,w in enumerate(windows):
        check(type(w['ns']) is int and w['ns']>=200000000 and type(w['queries']) is int
              and w['queries']>0 and w['position']==orders()[index].index(route)
              and w['last']==(index*13+w['queries']-1)%(8192//batch)
              and 0<=w['error']<=tolerance,'window coverage, timing or reference')
    count = sum(w['queries'] for w in windows)
    elapsed = sum(w['ns'] for w in windows)
    check(all(type(t) is int and t>0 and type(c) is int and c>0 for t,c in hist)
          and all(a[0]<b[0] for a,b in zip(hist,hist[1:]))
          and sum(c for _,c in hist)==count and sum(t*c for t,c in hist)<=elapsed,'latency histogram')
    def rank(k):
        subtotal = 0
        for ns,n in hist:
            subtotal += n
            if subtotal>=k:
                return ns/1000
        raise ValueError('latency rank')
    return dict(queries=count,ns=elapsed,contexts_s=rate(windows,batch),
                p50_us=(rank((count+1)//2)+rank((count+2)//2))/2,
                p95_us=rank((95*count+99)//100),
                second_half_ratio=rate(windows[5:],batch)/rate(windows[:5],batch))


def comparison(records,rates,left,right):
    wins = sum(a['queries']*b['ns']>b['queries']*a['ns'] for a,b in
               zip(records[left]['windows'],records[right]['windows']))
    ratio = rates[left]['contexts_s']/rates[right]['contexts_s']
    return dict(rate_ratio=ratio, paired_wins=wins, qualifies=ratio>1.05 and wins>=8)


def assess(spec,result):
    gate = spec['gates']
    check(list(spec['inference']['routes'])==ROUTES and set(result['models'])=={'compact','wide'},
          'profile set')
    top = {}
    for model in spec['fit']['models']:
        name = model['id']
        r = result['models'][name]
        check(set(r['quality'])==set(ROUTES) and set(r['timing'])=={'1','64','512'},'missing route')
        q = {key:quality(v['domains'],result['domains']) for key,v in r['quality'].items()}
        gates = dict(storage=r['packed_bytes']/r['dense_bytes']<=gate['max_payload_fraction'],
                     numerical=all(0<=v['max_error']<=gate['max_abs_logit_error'] for v in r['quality'].values()),
                     bpc=True, accuracy=True, useful=True)
        for path in ('packed','packed_graph'):
            for group in DOMAINS:
                f = q['dense' if path=='packed' else 'dense_graph'][group]
                p = q[path][group]
                gates['bpc'] &= p['bpc']-f['bpc']<=gate['max_bpc_increase']
                gates['accuracy'] &= f['accuracy']-p['accuracy']<=gate['max_accuracy_drop']
                gates['useful'] &= p['gain_over_unigram']>=gate['min_bpc_gain_over_unigram']
        batches = {}
        for size in ('1','64','512'):
            items = r['timing'][size]
            check(set(items)==set(ROUTES),'missing timing path')
            stats = {p:route_stats(items[p],int(size),p,gate['max_abs_logit_error']) for p in ROUTES}
            relative = {a+'/'+b:comparison(items,stats,a,b) for a,b in PAIRS}
            gates['rate_'+size] = (stats['packed_graph']['contexts_s']>=
                                  gate['min_graph_packed_contexts_per_second'][size])
            if size=='512':
                gates['bulk_vs_cpu'] = (relative['packed_graph/cpu']['rate_ratio']>=
                                        gate['min_graph_packed_rate_vs_cpu_at_512'])
            batches[size] = dict(rates=stats, relative=relative)
        top[name] = dict(quality=q,batches=batches,gates=gates,all_gates=all(gates.values()))
    claims = {}
    for size in ('1','64','512'):
        claims[size] = [a+'/'+b for a,b in PAIRS if all(
            t['batches'][size]['relative'][a+'/'+b]['qualifies'] for t in top.values())]
    return dict(models=top,qualified_pairs=claims,
                all_gates=all(t['all_gates'] for t in top.values()))
