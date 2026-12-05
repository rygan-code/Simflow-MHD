from pathlib import Path
import h5py,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(r'E:\paper\On the stability of active galactic nucleus driven jet\Moll球坐标对齐')
root.mkdir(exist_ok=True)
mesh=Path(__file__).parent/'outputs/paper-rottrue-20260909-185443-477/spherical_mesh.h5'
with h5py.File(mesh) as h: a=h['coords'][::8,::8,::16,:]
fig=plt.figure(figsize=(12,5),layout='constrained')
ax=fig.add_subplot(121,projection='3d')
for k in (0,-1):
    ax.plot_wireframe(a[k,:,:,0],a[k,:,:,1],a[k,:,:,2],color='#347caa',linewidth=.45)
for j in (0,-1):
    ax.plot_wireframe(a[:,j,:,0],a[:,j,:,1],a[:,j,:,2],color='#347caa',linewidth=.45)
ax.plot([0,0],[5,1005],[0,0],color='#db5137',lw=2,label='Jet axis (+y)')
ax.set(xlabel='x',ylabel='y',zlabel='z',title='Spherical wedge: full extent')
ax.set_box_aspect((.6,1,.6));ax.view_init(elev=20,azim=-35);ax.legend(fontsize=8)
bx=fig.add_subplot(122)
r=np.geomspace(5,15,50);phi=np.linspace(np.pi/2-np.deg2rad(16.9),np.pi/2+np.deg2rad(16.9),25)
for p in phi: bx.plot(r*np.cos(p),r*np.sin(p),c='#347caa',lw=.45)
for ri in r: bx.plot(ri*np.cos(phi),ri*np.sin(phi),c='#347caa',lw=.45)
cap=np.linspace(np.pi/2-np.arcsin(.1),np.pi/2+np.arcsin(.1),100)
bx.plot(5*np.cos(cap),5*np.sin(cap),c='#db5137',lw=4,label='Rotating spherical cap (Rb=0.5)')
bx.set(xlabel='x',ylabel='y',title='Base geometry: equatorial slice (schematic spacing)');bx.set_aspect('equal');bx.legend(fontsize=8)
fig.suptitle('Moll 2009 geometry: r = 5 to 1005, angular widths = 33.8 deg\nFull mesh: 768 x 128 x 128; left shows a subset of grid lines',fontsize=12)
fig.savefig(root/'spherical_wedge.png',dpi=180)
