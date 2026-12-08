"""Diagnostics for the supported parametric steady PINN; pressure is kinematic."""
import numpy as np
import torch
from equation.navier_stokes import gradient, residual


def evaluate_pde_residuals(model, cfg, points, batch_size=256):
    values=[]
    with torch.enable_grad():
        for batch in points.split(batch_size):
            values.append(residual(model,batch,cfg['problem']['geometry']).detach().cpu())
    r=torch.cat(values).numpy()
    return {k:{'rmse':float(np.sqrt(np.mean(r[:,i]**2))),'max_abs':float(np.abs(r[:,i]).max())}
            for i,k in enumerate(('momentum_x','momentum_y','continuity'))}


def _tensor(model,xy,re):
    p=next(model.parameters())
    return torch.as_tensor(np.column_stack((xy,np.full(len(xy),re))),device=p.device,dtype=p.dtype)


def evaluate_mass_balance(model,cfg,re,n=128):
    g=cfg['problem']['geometry'];H,L,D,U=(g[k] for k in ('height','length','diameter','mean_velocity'))
    q=(np.arange(n)+.5)/n
    def uv(xy):
        with torch.no_grad():return model(_tensor(model,xy,re))[:,:2].cpu().numpy()
    qi=H*uv(np.column_stack((q*0,H*q)))[:,0].mean()
    qo=H*uv(np.column_stack((q*0+L,H*q)))[:,0].mean()
    bottom=-L*uv(np.column_stack((L*q,q*0)))[:,1].mean()
    top=L*uv(np.column_stack((L*q,q*0+H)))[:,1].mean()
    a=2*np.pi*q;normal=np.column_stack((np.cos(a),np.sin(a)))
    xy=np.array([g['center_x'],g['center_y']])+D/2*normal
    cylinder=-np.pi*D*np.sum(uv(xy)*normal,axis=1).mean()
    return {'inlet':float(qi),'outlet':float(qo),'target':U*H,
            'relative_inlet_outlet_imbalance':float(abs(qo-qi)/(U*H)),
            'relative_net_flux':float(abs(qo-qi+bottom+top+cylinder)/(U*H)),
            'unit':'m^2/s per unit span'}


def evaluate_force_coefficients(model,cfg,re,n=128):
    g=cfg['problem']['geometry'];D,U,rho=(g[k] for k in ('diameter','mean_velocity','density'))
    nu=U*D/re;angle=2*np.pi*np.arange(n)/n
    normal=np.column_stack((np.cos(angle),np.sin(angle)))
    xy=np.array([g['center_x'],g['center_y']])+D/2*normal
    with torch.enable_grad():
        coords=_tensor(model,xy,re).requires_grad_();pred=model(coords)
        du=gradient(pred[:,0],coords).detach().cpu().numpy()
        dv=gradient(pred[:,1],coords).detach().cpu().numpy()
        pressure=pred[:,2].detach().cpu().numpy()*rho
    nx,ny=normal.T;mu=rho*nu;shear=mu*(du[:,1]+dv[:,0])
    visc=np.column_stack((2*mu*du[:,0]*nx+shear*ny,shear*nx+2*mu*dv[:,1]*ny))
    force=(-pressure[:,None]*normal+visc).mean(0)*np.pi*D
    coeff=force/(.5*rho*U**2*D)
    return {'cd':float(coeff[0]),'cl':float(coeff[1]),'quadrature_points':n,
            'note':'PINN wall stress diagnostic; reliable only after field/gradient convergence'}
