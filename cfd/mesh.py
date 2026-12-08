"""O-grid de quadriláteros junto ao cilindro, triângulos no restante do canal."""
import math

def geometry(c):
    L,H,cx,cy,D,z=(c[k] for k in ('length','height','center_x','center_y','diameter','thickness'))
    r=D/2; hc=c['mesh_cylinder']; hf=c['mesh_far']
    a=min(1.2*D,.7*min(cx,L-cx,cy,H-cy))
    if a<=1.2*r:raise ValueError('Sem espaço para O-grid em torno do cilindro')
    nt=max(8,math.ceil(math.pi*r/(4*hc)))
    nr=max(10,math.ceil((a-r)/hc))
    lines=['SetFactory("Built-in");',f'Point(1)={{{cx},{cy},0,{hc}}};']
    offsets=[(a,0),(a,a),(0,a),(-a,a),(-a,0),(-a,-a),(0,-a),(a,-a)]
    for i,(dx,dy) in enumerate(offsets):
        angle=i*math.pi/4
        lines += [f'Point({2+i})={{{cx+r*math.cos(angle)},{cy+r*math.sin(angle)},0,{hc}}};',
                  f'Point({12+i})={{{cx+dx},{cy+dy},0,{hf}}};']
    for i in range(8):
        j=(i+1)%8
        lines += [f'Circle({100+i})={{{2+i},1,{2+j}}};',f'Line({200+i})={{{12+i},{12+j}}};',
                  f'Line({300+i})={{{2+i},{12+i}}};']
    for i in range(8):
        j=(i+1)%8
        lines += [f'Curve Loop({1+i})={{{100+i},{300+j},-{200+i},-{300+i}}};',
                  f'Plane Surface({1+i})={{{1+i}}};']
    for i,(x,y) in enumerate(((0,0),(L,0),(L,H),(0,H))):lines.append(f'Point({22+i})={{{x},{y},0,{hf}}};')
    for i in range(4):lines.append(f'Line({400+i})={{{22+i},{22+(i+1)%4}}};')
    lines += ['Curve Loop(19)={400,401,402,403};','Curve Loop(20)={-207,-206,-205,-204,-203,-202,-201,-200};',
              'Plane Surface(9)={19,20};',f'Transfinite Curve {{100:107,200:207}}={nt+1};',
              f'Transfinite Curve {{300:307}}={nr+1} Using Progression 1.04;',
              'Transfinite Surface {1:8};','Recombine Surface {1:8};',
              f'Extrude {{0,0,{z}}} {{ Surface{{1:9}}; Layers{{1}}; Recombine; }}',
              f'L={L}; H={H}; cx={cx}; cy={cy}; r={r}; z={z}; eps=1e-6;',
              'front[] = Surface In BoundingBox{-eps,-eps,-eps,L+eps,H+eps,eps};',
              'back[] = Surface In BoundingBox{-eps,-eps,z-eps,L+eps,H+eps,z+eps};',
              'inlet[] = Surface In BoundingBox{-eps,-eps,-eps,eps,H+eps,z+eps};',
              'outlet[] = Surface In BoundingBox{L-eps,-eps,-eps,L+eps,H+eps,z+eps};',
              'bottom[] = Surface In BoundingBox{-eps,-eps,-eps,L+eps,eps,z+eps};',
              'top[] = Surface In BoundingBox{-eps,H-eps,-eps,L+eps,H+eps,z+eps};',
              'cylinder[] = Surface In BoundingBox{cx-r-eps,cy-r-eps,-eps,cx+r+eps,cy+r+eps,z+eps};',
              'volumes[] = Volume In BoundingBox{-eps,-eps,-eps,L+eps,H+eps,z+eps};',
              'Physical Surface("inlet")={inlet[]};','Physical Surface("outlet")={outlet[]};',
              'Physical Surface("walls")={top[],bottom[]};','Physical Surface("cylinder")={cylinder[]};',
              'Physical Surface("frontAndBack")={front[],back[]};','Physical Volume("fluid")={volumes[]};',
              f'Mesh.MeshSizeMin={hc}; Mesh.MeshSizeMax={hf}; Mesh.Algorithm=6; Mesh.MshFileVersion=2.2;']
    if c.get('mesh_wake'):
        # A common wake box for every Re; the O-grid itself stays transfinite.
        lines += ['Field[1] = Box;', f'Field[1].VIn = {c["mesh_wake"]};',
                  f'Field[1].VOut = {hf};', f'Field[1].XMin = {cx};',
                  f'Field[1].XMax = {min(L,cx+c.get("wake_length_diameters",10)*D)};',
                  f'Field[1].YMin = {max(0,cy-D)};',
                  f'Field[1].YMax = {min(H,cy+D)};',
                  f'Field[1].ZMin = {-z};',f'Field[1].ZMax = {2*z};',
                  'Background Field = 1;']
    return '\n'.join(lines)+'\n'
