"""Compare equal-time completed control and rotation runs; static scientific figure."""
from pathlib import Path
import argparse, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser()
p.add_argument('control',type=Path); p.add_argument('rotation',type=Path); p.add_argument('output',type=Path)
a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
for d in (a.control,a.rotation):
    assert (d/'completed.txt').exists(),f'Incomplete run: {d}'
c=np.genfromtxt(a.control/'diagnostics.csv',delimiter=',',names=True)
r=np.genfromtxt(a.rotation/'diagnostics.csv',delimiter=',',names=True)
assert abs(c['time'][-1]-r['time'][-1])<1e-12
cs=np.genfromtxt(a.control/f"slice_{int(c['step'][-1])}.csv",delimiter=',',names=True)
rs=np.genfromtxt(a.rotation/f"slice_{int(r['step'][-1])}.csv",delimiter=',',names=True)
for col in ('x','y','z'): assert np.allclose(cs[col],rs[col])
nx=len(np.unique(rs['x'])); nz=len(np.unique(rs['z']))
x=rs['x'].reshape(nz,nx); z=rs['z'].reshape(nz,nx)
fig,axs=plt.subplots(1,3,figsize=(13,5),constrained_layout=True)
for ax,data,title in ((axs[0],rs['bphi'],'Rotation: toroidal magnetic field'),(axs[1],rs['vz']-cs['vz'],'Axial velocity: rotation minus control')):
    v=max(abs(data.min()),abs(data.max()))
    im=ax.pcolormesh(x,z,data.reshape(nz,nx),cmap='RdBu_r',vmin=-v,vmax=v,shading='nearest',rasterized=True)
    fig.colorbar(im,ax=ax,shrink=.8)
    ax.set(xlabel='x / (2 Rb)',ylabel='z / (2 Rb)',title=title)
    ax.axhline(5,color='k',lw=1)
for d,label,col in ((c,'No rotation','#64748b'),(r,'Rotating base','#dc2626')):
    axs[2].semilogy(d['time'],d['toroidal_magnetic_energy'],label=label,color=col,lw=2)
axs[2].set(xlabel='Time [code units]',ylabel='Volume-integrated toroidal magnetic energy',title='Twisting signal and numerical baseline')
axs[2].grid(alpha=.2); axs[2].legend()
fig.suptitle(f'Moll-inspired 3D open-domain pilot | 16 x 16 x 32 | t = {r["time"][-1]:.3f}\nEarly launch test; Cartesian approximation; no temperature relaxation',fontsize=12)
fig.savefig(a.output/'moll_pilot_comparison.png',dpi=180)
fig.savefig(a.output/'moll_pilot_comparison.pdf')
summary={'control_directory':str(a.control.resolve()),'rotation_directory':str(a.rotation.resolve()),'time':float(r['time'][-1])}
for d,label in ((c,'control'),(r,'rotation')):
    summary[label]={name:float(d[name][-1]) for name in d.dtype.names}
    summary[label]['relative_mass_change']=float(d['mass'][-1]/d['mass'][0]-1)
    summary[label]['max_recorded_relative_divb']=float(max(d['relative_divb']))
summary['slice_max_abs_delta_vz']=float(max(abs(rs['vz']-cs['vz'])))
summary['slice_max_abs_rotation_bphi']=float(max(abs(rs['bphi'])))
# Interior slice sample excludes two cells adjacent to each open boundary.
mask=(abs(rs['x'])<.75)&(rs['z']>5.25)&(rs['z']<8.75)
summary['interior_slice_control_max_abs_vz']=float(max(abs(cs['vz'][mask])))
summary['interior_slice_max_abs_delta_vz']=float(max(abs((rs['vz']-cs['vz'])[mask])))
(a.output/'comparison_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
