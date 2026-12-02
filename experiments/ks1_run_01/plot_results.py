import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser(); p.add_argument('directory',type=Path); a=p.parse_args()
with (a.directory/'summary.csv').open() as f: rows=sorted(csv.DictReader(f),key=lambda r:int(r['n_qubits']))
x=[int(r['n_qubits']) for r in rows]
for name in ('baseline','fusion'):
    y=[float(r[f'{name}_median_ms']) for r in rows]
    lo=[v-float(r[f'{name}_q1_ms']) for v,r in zip(y,rows)]; hi=[float(r[f'{name}_q3_ms'])-v for v,r in zip(y,rows)]
    plt.errorbar(x,y,yerr=[lo,hi],marker='o',label=name,capsize=3)
plt.yscale('log'); plt.xlabel('Qubits'); plt.ylabel('Runtime (ms), median and IQR'); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(a.directory/'runtime.png',dpi=160); plt.close()
plt.plot(x,[float(r['speedup']) for r in rows],marker='o'); plt.axhline(1,linestyle='--'); plt.xlabel('Qubits'); plt.ylabel('Baseline / Fusion median runtime'); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(a.directory/'speedup.png',dpi=160); plt.close()
