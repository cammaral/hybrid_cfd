"""Diagnosticos independentes da loss para o cilindro fixo estacionario.
Coordenadas SI; p em Pa; residuos e contornos adimensionais.
"""
import numpy as np
import torch
from data.sampling import sample_points
from equation.navier_stokes import gradient, residuals


def tensor(model, xy, grad=False):
    parameter = next(model.parameters(), None)
    device, dtype = (parameter.device, parameter.dtype) if parameter is not None else ('cpu', torch.float64)
    return torch.as_tensor(xy, device=device, dtype=dtype).detach().requires_grad_(grad)


def stats(values):
    a = values.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(a).all():
        raise FloatingPointError('Diagnostico fisico nao finito')
    return dict(rmse=float(np.sqrt(np.mean(a*a))), max_abs=float(np.max(np.abs(a))))


def evaluate_pde_residuals(model, problem, points, batch_size=1024):
    values = []
    with torch.enable_grad():
        for batch in points.split(batch_size):
            values.append(residuals(model, batch.detach().requires_grad_(True), problem).detach())
    r = torch.cat(values)
    return {name: stats(r[:,i]) for i,name in enumerate(('momentum_x','momentum_y','continuity'))}


def evaluate_boundary_conditions(model, problem, points):
    U,D,P = problem.mean_velocity,problem.diameter,problem.density*problem.mean_velocity**2
    result = {}
    with torch.no_grad():
        for name in ('inlet','walls','cylinder'):
            x = points[name]; uv = model(x)[:,:2]/U
            if name == 'inlet':
                uv = uv - torch.stack((problem.inlet(x[:,1])/U, torch.zeros_like(x[:,1])),1)
            if name == 'walls':
                for label,mask in (('wall_lower',x[:,1]==0),('wall_upper',x[:,1]>0)):
                    result[label] = {k:stats(uv[mask,i]) for i,k in enumerate(('u','v'))}
            else:
                result[name] = {k:stats(uv[:,i]) for i,k in enumerate(('u','v'))}
    with torch.enable_grad():
        x = points['outlet'].detach().requires_grad_(True); out = model(x)
        result['outlet'] = dict(p=stats(out[:,2]/P), du_dx=stats(gradient(out[:,0],x)[:,0]*D/U),
                               dv_dx=stats(gradient(out[:,1],x)[:,0]*D/U))
    return result


def evaluate_mass_balance(model, problem, n=1024):
    # Integracao midpoint, sem duplicar cantos. Fluxos com normais externas do fluido.
    q = (np.arange(n)+.5)/n
    H,L,R = problem.height,problem.length,problem.diameter/2
    a = 2*np.pi*q; normals = np.column_stack((np.cos(a),np.sin(a)))
    circle = np.array([problem.center_x,problem.center_y])+R*normals
    def uv(xy):
        with torch.no_grad():
            return model(tensor(model,xy))[:,:2].cpu().numpy().astype(np.float64)
    qi = H*uv(np.column_stack((np.zeros(n),H*q)))[:,0].mean()
    qo = H*uv(np.column_stack((np.full(n,L),H*q)))[:,0].mean()
    low = -L*uv(np.column_stack((L*q,np.zeros(n))))[:,1]
    high = L*uv(np.column_stack((L*q,np.full(n,H))))[:,1]
    cyl = -2*np.pi*R*np.sum(uv(circle)*normals,axis=1)
    target = problem.mean_velocity*H
    return dict(inlet=float(qi), outlet=float(qo), theoretical=target,
                relative_inlet_error=float(abs(qi-target)/target), relative_outlet_error=float(abs(qo-target)/target),
                relative_inlet_outlet_imbalance=float(abs(qo-qi)/target),
                relative_net_flux=float(abs(qo-qi+low.mean()+high.mean()+cyl.mean())/target),
                relative_solid_absolute_flux=float((abs(low).mean()+abs(high).mean()+abs(cyl).mean())/target),
                unit='m^2/s (por unidade de espessura)')


def evaluate_force_coefficients(model, problem, n=1024):
    R = problem.diameter/2; mu = problem.density*problem.viscosity
    a = 2*np.pi*np.arange(n)/n
    normals = np.column_stack((np.cos(a),np.sin(a)))
    xy = np.array([problem.center_x,problem.center_y])+R*normals
    with torch.enable_grad():
        x = tensor(model,xy,True); state = model(x)
        du,dv = (gradient(state[:,i],x).detach().cpu().numpy().astype(np.float64) for i in (0,1))
        pressure = state[:,2].detach().cpu().numpy().astype(np.float64)
    nx,ny = normals.T
    shear = mu*(du[:,1]+dv[:,0])
    visc = np.column_stack((2*mu*du[:,0]*nx+shear*ny, shear*nx+2*mu*dv[:,1]*ny))
    pref = .5*problem.density*problem.mean_velocity**2*problem.diameter
    cp = (-pressure[:,None]*normals).mean(0)*2*np.pi*R/pref
    cv = visc.mean(0)*2*np.pi*R/pref
    total = cp+cv
    return dict(cd=float(total[0]),cl=float(total[1]),cd_pressure=float(cp[0]),cl_pressure=float(cp[1]),
                cd_viscous=float(cv[0]),cl_viscous=float(cv[1]),angular_points=n)


def evaluate_pressure_difference(model, problem):
    R=problem.diameter/2
    with torch.no_grad():
        p=model(tensor(model,[[problem.center_x-R,problem.center_y],[problem.center_x+R,problem.center_y]]))[:,2]
    return dict(front_pa=float(p[0]),rear_pa=float(p[1]),delta_p_pa=float(p[0]-p[1]))


def evaluate_physics(model, problem, seed=98321):
    if problem.mode != 'steady':
        return dict(available=False, reason='Diagnosticos integrais implementados apenas para cilindro fixo estacionario')
    was_training=model.training; model.eval()
    try:
        counts=dict(interior=8192,inlet=512,walls=1024,cylinder=1024,outlet=512,initial=0)
        param=next(model.parameters())
        points=sample_points(problem,counts,seed,param.device,param.dtype)
        # Seed independente; malha angular de BC deslocada em relacao ao treino.
        forces=[evaluate_force_coefficients(model,problem,n) for n in (1024,2048,4096)]
        return dict(available=True, evaluation_seed=seed, counts=counts,
                    residuals=evaluate_pde_residuals(model,problem,points['interior']),
                    boundaries=evaluate_boundary_conditions(model,problem,points),
                    mass=evaluate_mass_balance(model,problem),forces=forces[-1],force_quadrature=forces,
                    pressure=evaluate_pressure_difference(model,problem))
    finally:
        model.train(was_training)
