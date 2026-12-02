"""Memory-bounded extension of QGF paired CPU measurements; Python 3.10+."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMBA_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var] = '1'
import argparse, csv, gc, hashlib, importlib, json, platform, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import numba

GIB = 1 << 30
CHUNK = 1 << 20
ROOT = Path(__file__).resolve().parent

def memory_available():
    """Conservative Linux host/cgroup estimate; not a reservation."""
    info = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            k, v = line.split(':', 1)
            if k in ('MemAvailable','MemTotal'):
                info[k] = int(v.split()[0])*1024
    except OSError:
        pass
    limits = [info['MemAvailable']] if 'MemAvailable' in info else []
    try:
        for entry in Path('/proc/self/cgroup').read_text().splitlines():
            _, controllers, relative = entry.split(':', 2)
            if controllers == '':
                root = Path('/sys/fs/cgroup'); names = ('memory.max','memory.current')
            elif 'memory' in controllers.split(','):
                root = Path('/sys/fs/cgroup/memory'); names = ('memory.limit_in_bytes','memory.usage_in_bytes')
            else:
                continue
            folder = root / relative.lstrip('/')
            for p in [folder, *folder.parents]:
                if p != root and root not in p.parents: continue
                try:
                    cap = (p/names[0]).read_text().strip()
                    if cap != 'max' and int(cap) < (1<<60):
                        limits.append(max(0,int(cap)-int((p/names[1]).read_text())))
                except (OSError, ValueError): pass
    except OSError: pass
    if not limits:
        try:
            import psutil
            limits.append(psutil.virtual_memory().available)
        except ImportError: pass
    return min(limits) if limits else None

def load_methods(upstream=None):
    if upstream:
        p=Path(upstream).resolve()
        if not all((p/f).is_file() for f in ('baseline.py','fusion.py','common.py')):
            raise SystemExit(f'Original A/B files missing in {p}')
        sys.path.insert(0,str(p))
        b=importlib.import_module('baseline'); f=importlib.import_module('fusion')
        methods={'baseline':b._baseline_targets_kernel,'fusion':f._fusion_kernel}
        files=[p/x for x in ('baseline.py','fusion.py','common.py')]
        try: commit=subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError): commit=None
        origin={'mode':'upstream','path':str(p),'commit':commit}
    else:
        import kernels as k
        methods={'baseline':k._baseline_targets_kernel,'fusion':k._fusion_kernel}
        files=[ROOT/'kernels.py']; origin={'mode':'standalone_kernel_extraction','reference':'PR9 f62cd78'}
    origin['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*files,Path(__file__)]}
    return methods,origin

def slices(size):
    for start in range(0,size,CHUNK): yield slice(start,min(start+CHUNK,size))

def fill_state(a,seed):
    rng=np.random.default_rng(seed)
    norm2=0.0
    for s in slices(a.size):
        v=a[s]; rng.standard_normal(out=v.view(np.float64)); norm2+=float(np.vdot(v,v).real)
    scale=1.0/np.sqrt(norm2)
    for s in slices(a.size): a[s]*=scale

def compare(a,b):
    err2=ref2=maxerr=maxref=0.0
    for s in slices(a.size):
        ref=a[s]; diff=ref-b[s]
        err2+=float(np.vdot(diff,diff).real); ref2+=float(np.vdot(ref,ref).real)
        maxerr=max(maxerr,float(np.max(np.abs(diff))))
        maxref=max(maxref,float(np.max(np.abs(ref))))
    return {'relative_l2_error':float(np.sqrt(err2/ref2)), 'max_abs_error':maxerr,
            'relative_max_error':maxerr/maxref,'baseline_norm':float(np.sqrt(ref2))}

def independent_check(methods):
    h=np.array([[1,1],[1,-1]],dtype=np.float64)/np.sqrt(2)
    count=0
    for n in range(2,7):
        source=np.empty(1<<n,dtype=np.complex128); fill_state(source,42)
        for q1 in range(n):
            for q2 in range(n):
                if q1==q2: continue
                op=np.ones((1,1))
                for q in reversed(range(n)): op=np.kron(op,h if q in (q1,q2) else np.eye(2))
                for inp in (source,np.eye(1,1<<n,0,dtype=np.complex128).ravel()):
                    expected=op@inp
                    for method in methods.values():
                        actual=inp.copy(); method(actual,q1,q2)
                        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-14); count+=1
    return count

def write_csv(path,rows):
    if not rows: return
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    tmp.replace(path)

def write_json(path,data):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(path)

def run_case(n,q1,q2,methods,args):
    size=1<<n; state_bytes=16*size
    reserve=max(GIB,int(0.10*2*state_bytes)); need=2*state_bytes+reserve
    available=memory_available()
    print(f'n={n}: two arrays={2*state_bytes/GIB:.3f} GiB, estimated headroom={reserve/GIB:.2f} GiB, available={available/GIB if available is not None else "unknown"}',flush=True)
    if available is None or available<need:
        raise MemoryError(f'Need >= {need/GIB:.2f} GiB available (host/cgroup); current={available}. Request more RAM.')
    source=np.empty(size,dtype=np.complex128); work=np.empty_like(source)
    fill_state(source,args.seed)
    # Full-state comparison using only two arrays. Regenerate original afterwards.
    np.copyto(work,source); methods['baseline'](work,q1,q2); methods['fusion'](source,q1,q2)
    errors=compare(work,source)
    if not all(np.isfinite(x) for x in errors.values()) or max(errors['relative_l2_error'],errors['relative_max_error'],abs(errors['baseline_norm']-1))>1e-10:
        raise ArithmeticError(f'Correctness failed: {errors}')
    fill_state(source,args.seed)
    print(f'  full-state validation passed: {errors}',flush=True)
    for i in range(args.warmup_iterations):
        for name in ('baseline','fusion') if i%2==0 else ('fusion','baseline'):
            np.copyto(work,source); methods[name](work,q1,q2)
    rows=[]
    for i in range(args.repeats):
        for order,name in enumerate(('baseline','fusion') if i%2==0 else ('fusion','baseline'),1):
            fn=methods[name]; np.copyto(work,source)
            t=time.perf_counter_ns(); fn(work,q1,q2); ns=time.perf_counter_ns()-t
            rows.append(dict(n_qubits=n,target0=q1,target1=q2,round=i+1,order=order,method=name,time_ns=ns,time_ms=ns/1e6))
    stats={}
    for name in methods:
        times=np.array([r['time_ms'] for r in rows if r['method']==name]); q=np.quantile(times,[.25,.5,.75]); traffic=(4 if name=='baseline' else 2)*state_bytes
        stats.update({f'{name}_median_ms':float(q[1]),f'{name}_q1_ms':float(q[0]),f'{name}_q3_ms':float(q[2]),f'{name}_iqr_ms':float(q[2]-q[0]),f'{name}_min_ms':float(times.min()),f'{name}_max_ms':float(times.max()),f'{name}_logical_bytes':traffic,f'{name}_logical_GBps':traffic/(q[1]/1000)/1e9})
    summary=dict(n_qubits=n,target0=q1,target1=q2,state_bytes=state_bytes,arrays_bytes=2*state_bytes,repeats=args.repeats,warmup_iterations=args.warmup_iterations,**stats,speedup=stats['baseline_median_ms']/stats['fusion_median_ms'],**errors)
    print(f'  Baseline={stats["baseline_median_ms"]:.3f} ms, Fusion={stats["fusion_median_ms"]:.3f} ms, speedup={summary["speedup"]:.3f}x',flush=True)
    return rows,summary

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ns',nargs='+',type=int,default=[28,30,32]); p.add_argument('--targets',nargs=2,type=int,default=[0,1]); p.add_argument('--repeats',type=int,default=20); p.add_argument('--warmup-iterations',type=int,default=10); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path,default=ROOT/'results'); p.add_argument('--upstream',type=Path); p.add_argument('--self-test',action='store_true'); p.add_argument('--plan',action='store_true')
    a=p.parse_args(); q1,q2=a.targets
    if not (a.repeats>=1 and a.warmup_iterations>=1 and a.seed>=0 and q1!=q2 and min(q1,q2)>=0 and len(set(a.ns))==len(a.ns) and all(2<=n<=36 and max(q1,q2)<n for n in a.ns)): p.error('Require distinct n=2..36, valid distinct targets, positive repeats/warmups, nonnegative seed')
    if a.plan:
        for n in a.ns:
            b=32*(1<<n); print(f'n={n}: 1 array={b/2/GIB:g} GiB; 2 arrays={b/GIB:g} GiB; minimum free estimate={(b+max(GIB,int(.1*b)))/GIB:g} GiB')
        print('Available bytes:',memory_available()); return
    methods,origin=load_methods(a.upstream); checks=independent_check(methods); print(f'Independent Kronecker checks: {checks} passed',flush=True)
    if a.self_test: return
    out=a.output/('run_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')); out.mkdir(parents=True)
    env=dict(status='running',origin=origin,python=sys.version,numpy=np.__version__,numba=numba.__version__,platform=platform.platform(),cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,args=vars(a)|{'output':str(a.output),'upstream':str(a.upstream) if a.upstream else None},dtype='complex128',independent_checks=checks,policy='two preallocated arrays; np.copyto before each call outside timer; cache uncontrolled; alternating method order; serial CPU kernels; chunked interleaved Gaussian RNG (differs from original E seed mapping); full-state correctness outside timer; per-case CSV checkpoint',available_bytes=memory_available())
    try: env['lscpu']=subprocess.check_output(['lscpu'],text=True)
    except (OSError,subprocess.CalledProcessError): pass
    write_json(out/'environment.json',env); print('Results:',out,flush=True)
    raw=[]; summaries=[]
    try:
        for n in a.ns:
            r,s=run_case(n,q1,q2,methods,a); raw.extend(r); summaries.append(s); gc.collect()
            write_csv(out/'raw_timings.csv',raw); write_csv(out/'summary.csv',summaries)
        env['status']='complete'
    except BaseException as e:
        env['status']='failed'; env['error']=repr(e); raise
    finally:
        env['completed_ns']=[s['n_qubits'] for s in summaries]; write_json(out/'environment.json',env)
if __name__=='__main__': main()
