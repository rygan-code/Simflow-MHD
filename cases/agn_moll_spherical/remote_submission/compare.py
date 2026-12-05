import csv,json
from pathlib import Path

def rows(log):
    text=Path(log).read_text()
    line=[s for s in text.splitlines() if s.startswith('MOLL_SPHERICAL_OUTPUT=')][-1]
    with (Path(line.split('=',1)[1])/'diagnostics.csv').open() as f:return list(csv.DictReader(f))
a,b=rows('cpu.log'),rows('gpu.log')
assert len(a)==len(b)
errors={}
for k in a[0]:
    errors[k]=max(abs(float(x[k])-float(y[k])) for x,y in zip(a,b))
    scale=max(abs(float(x[k])) for x in a)
    assert errors[k]<=1e-12+1e-7*scale,(k,errors[k],scale)
Path('cpu_gpu_comparison.json').write_text(json.dumps(errors,indent=2))
print('PASS: CPU/GPU diagnostics within rtol=1e-7, atol=1e-12')
