"""Normalized stationary Navier-Stokes + boundary + optional CFD loss."""
import torch
from equation.navier_stokes import gradient, inlet_profile, residual
from utils.sampling import sample_bundle

KEYS=('pde_u','pde_v','continuity','inlet','outlet','walls','cylinder','data_u','data_v','data_p')


def loss_parts(net, cfg, bundle, data=None):
    g=cfg['problem']['geometry']; U=g['mean_velocity']; D=g['diameter']; out={}
    z = residual(net,bundle['interior'],g)
    for k,i in (('pde_u',0),('pde_v',1),('continuity',2)):
        out[k]=z[:,i].square().mean()
    x=bundle['inlet']; pred=net(x)
    uin=inlet_profile(x[:,1],g)
    out['inlet']=(((pred[:,0]-uin)/U).square()+(pred[:,1]/U).square()).mean()
    for boundary in ('walls','cylinder'):
        pred=net(bundle[boundary]);out[boundary]=(pred[:,:2]/U).square().sum(dim=-1).mean()
    xo=bundle['outlet'].detach().requires_grad_(True)
    op=net(xo)
    dudx=gradient(op[:,0],xo)[:,0]
    dvdx=gradient(op[:,1],xo)[:,0]
    out['outlet']=((op[:,2]/U**2).square()+ (dudx*D/U).square()+(dvdx*D/U).square()).mean()
    if data is not None:
        x,truth=data
        pred=net(x)
        scales=(U,U,U*U)
        for i,k in enumerate(('data_u','data_v','data_p')):
            out[k]=((pred[:,i]-truth[:,i])/scales[i]).square().mean()
    weights=cfg['loss_weights']
    total=sum(float(weights[k])*v for k,v in out.items())
    return total,out
