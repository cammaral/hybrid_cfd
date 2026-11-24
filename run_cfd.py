#!/usr/bin/env python3
"""Um cilindro fixo, OpenFOAM.com/ESI, Python sem dependências externas."""
import argparse
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from cfd.mesh import geometry as ogrid_geometry

ROOT = Path(__file__).resolve().parent


def header(name, cls="dictionary"):
    return f"FoamFile\n{{ version 2.0; format ascii; class {cls}; object {name}; }}\n"


def validate(c):
    if c["mode"] not in ("steady", "transient"):
        raise ValueError("mode: steady ou transient")
    if c.get("mesh_type", "triangular") not in ("triangular", "ogrid"):
        raise ValueError("mesh_type: triangular ou ogrid")
    if c.get("velocity_gradient", "auto") not in ("auto", "Gauss linear", "cellLimited Gauss linear 1", "leastSquares"):
        raise ValueError("velocity_gradient inválido")
    for key, value in c.items():
        if key not in ("mode", "mesh_type", "velocity_gradient") and (isinstance(value, bool) or not isinstance(value, (int, float))
                              or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{key}: esperado número positivo finito")
    if type(c["max_iterations"]) is not int:
        raise ValueError("max_iterations precisa ser inteiro")
    r = c["diameter"] / 2
    if not (r < c["center_x"] < c["length"] - r and r < c["center_y"] < c["height"] - r):
        raise ValueError("O cilindro precisa estar dentro do canal")
    if c["mesh_cylinder"] > c["mesh_far"]:
        raise ValueError("mesh_cylinder deve ser <= mesh_far")
    if c["delta_t"] > c["max_delta_t"] or c["max_courant"] > 1:
        raise ValueError("Exigido delta_t <= max_delta_t e max_courant <= 1")
    if c["mode"] == "steady" and c["reynolds"] > 40:
        raise ValueError("Este script exige --mode transient para Re > 40 (limite operacional conservador)")
    if c["reynolds"] > 200:
        raise ValueError("Escopo inicial: Re <= 200; valores maiores exigem rever o modelo 2D laminar")


def geometry(c):
    if c.get("mesh_type", "triangular") == "ogrid":
        return ogrid_geometry(c)
    # Uma camada de prismas em z; Gmsh só gera a malha, OpenFOAM resolve o CFD.
    L, H, x, y, r, z = (c[k] for k in ("length", "height", "center_x", "center_y", "diameter", "thickness"))
    r /= 2
    return f'''SetFactory("OpenCASCADE");
L={L}; H={H}; cx={x}; cy={y}; r={r}; z={z}; eps=1e-6;
Rectangle(1) = {{0,0,0,L,H}};
Disk(2) = {{cx,cy,0,r,r}};
fluid[] = BooleanDifference{{ Surface{{1}}; Delete; }}{{ Surface{{2}}; Delete; }};
ex[] = Extrude {{0,0,z}} {{ Surface{{fluid[0]}}; Layers{{1}}; Recombine; }};
front[] = Surface In BoundingBox{{-eps,-eps,-eps,L+eps,H+eps,eps}};
back[] = Surface In BoundingBox{{-eps,-eps,z-eps,L+eps,H+eps,z+eps}};
inlet[] = Surface In BoundingBox{{-eps,-eps,-eps,eps,H+eps,z+eps}};
outlet[] = Surface In BoundingBox{{L-eps,-eps,-eps,L+eps,H+eps,z+eps}};
bottom[] = Surface In BoundingBox{{-eps,-eps,-eps,L+eps,eps,z+eps}};
top[] = Surface In BoundingBox{{-eps,H-eps,-eps,L+eps,H+eps,z+eps}};
cylinder[] = Surface In BoundingBox{{cx-r-eps,cy-r-eps,-eps,cx+r+eps,cy+r+eps,z+eps}};
Physical Surface("inlet") = {{inlet[]}};
Physical Surface("outlet") = {{outlet[]}};
Physical Surface("walls") = {{top[],bottom[]}};
Physical Surface("cylinder") = {{cylinder[]}};
Physical Surface("frontAndBack") = {{front[],back[]}};
Physical Volume("fluid") = {{ex[1]}};
Field[1] = Distance;
Field[1].SurfacesList = {{cylinder[]}};
Field[1].Sampling = 200;
Field[2] = Threshold;
Field[2].InField = 1;
Field[2].SizeMin = {c['mesh_cylinder']};
Field[2].SizeMax = {c['mesh_far']};
Field[2].DistMin = 0.5*r;
Field[2].DistMax = {c['refinement_distance']};
Background Field = 2;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeMin = {c['mesh_cylinder']};
Mesh.MeshSizeMax = {c['mesh_far']};
Mesh.MshFileVersion = 2.2;
'''


def write_case(case, c):
    for directory in ("0", "constant", "system", "mesh"):
        (case / directory).mkdir(parents=True, exist_ok=True)
    def put(path, text, cls="dictionary"):
        (case / path).write_text(header(Path(path).name, cls) + text)
    nu = c["mean_velocity"] * c["diameter"] / c["reynolds"]
    steady = c["mode"] == "steady"
    solver = "simpleFoam" if steady else "pimpleFoam"
    velocity_gradient = c.get("velocity_gradient", "auto")
    if velocity_gradient == "auto":
        velocity_gradient = "Gauss linear" if steady else "cellLimited Gauss linear 1"
    (case / "mesh/cylinder.geo").write_text(geometry(c))
    put("constant/transportProperties", f"transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] {nu:.16g};\n")
    put("constant/turbulenceProperties", "simulationType laminar;\n")
    H, umax = c["height"], 1.5 * c["mean_velocity"]
    put("0/U", f'''dimensions [0 1 -1 0 0 0 0];
internalField uniform (0 0 0);
boundaryField
{{
 inlet
 {{
  type codedFixedValue;
  value uniform (0 0 0);
  name parabolicInlet;
  code
  #{{
   const vectorField& centres = patch().Cf();
   vectorField values(centres.size(), vector::zero);
   forAll(values, i)
   {{
    const scalar y = centres[i].y();
    values[i] = vector(4.0*{umax:.16g}*y*({H}-y)/({H}*{H}),0,0);
   }}
   operator==(values);
  #}};
 }}
 outlet {{ type zeroGradient; }}
 walls {{ type noSlip; }}
 cylinder {{ type noSlip; }}
 frontAndBack {{ type empty; }}
}}
''', "volVectorField")
    put("0/p", '''dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
 inlet { type zeroGradient; }
 outlet { type fixedValue; value uniform 0; }
 walls { type zeroGradient; }
 cylinder { type zeroGradient; }
 frontAndBack { type empty; }
}
''', "volScalarField")
    write_interval = c["end_time"] / math.ceil(c["end_time"] / c["write_interval"])
    time_controls = (f"endTime {c['max_iterations']}; deltaT 1; writeControl timeStep; writeInterval 100;"
                     if steady else f"""endTime {c['end_time']}; deltaT {c['delta_t']};
writeControl adjustableRunTime; writeInterval {write_interval:.16g};
adjustTimeStep yes; maxCo {c['max_courant']}; maxDeltaT {c['max_delta_t']};""")
    functions = f'''functions
{{
 coefficients
 {{
  type forceCoeffs; libs ("libforces.so");
  patches (cylinder); p p; U U;
  rho rhoInf; rhoInf {c['density']};
  CofR ({c['center_x']} {c['center_y']} 0);
  dragDir (1 0 0); liftDir (0 1 0); pitchAxis (0 0 1);
  magUInf {c['mean_velocity']}; lRef {c['diameter']};
  Aref {c['diameter'] * c['thickness']};
  writeControl timeStep; writeInterval 1;
 }}
'''
    for patch in ("inlet", "outlet"):
        functions += f''' flux_{patch}
 {{
  type surfaceFieldValue; libs ("libfieldFunctionObjects.so");
  regionType patch; name {patch}; operation sum; fields (phi);
  writeFields false; writeControl timeStep; writeInterval 1;
 }}
'''
    functions += "}\n"
    put("system/controlDict", f'''application {solver};
startFrom startTime; startTime 0; stopAt endTime;
{time_controls}
purgeWrite 0; writeFormat ascii; writePrecision 12;
runTimeModifiable true;
{functions}''')
    put("system/fvSchemes", f'''ddtSchemes {{ default {'steadyState' if steady else 'backward'}; }}
gradSchemes {{ default Gauss linear; grad(U) {velocity_gradient}; }}
divSchemes {{ default none; div(phi,U) {'bounded ' if steady else ''}Gauss linearUpwind grad(U);
 div((nuEff*dev2(T(grad(U))))) Gauss linear; }}
laplacianSchemes {{ default Gauss linear corrected; }}
interpolationSchemes {{ default linear; }}
snGradSchemes {{ default corrected; }}
wallDist {{ method meshWave; }}
''')
    algorithm = (f'''SIMPLE {{ nNonOrthogonalCorrectors 1; consistent yes;
 residualControl {{ p {c['residual_tolerance']}; U {c['residual_tolerance']}; }} }}
relaxationFactors {{ fields {{ p 0.3; }} equations {{ U 0.7; }} }}'''
                 if steady else '''PIMPLE { nOuterCorrectors 3; nCorrectors 2; nNonOrthogonalCorrectors 1; }
relaxationFactors { equations { U 1; } }''')
    put("system/fvSolution", f'''solvers
{{
 p {{ solver GAMG; tolerance 1e-10; relTol 0.01; smoother GaussSeidel; }}
 pFinal {{ $p; relTol 0; }}
 U {{ solver smoothSolver; smoother symGaussSeidel; tolerance 1e-10; relTol 0.01; }}
 UFinal {{ $U; relTol 0; }}
}}
{algorithm}
''')
    (case / "case.foam").touch()
    (case / "config_used.json").write_text(json.dumps({**c, "nu": nu, "solver": solver, "effective_velocity_gradient": velocity_gradient, "effective_write_interval": write_interval if not steady else 100}, indent=2) + "\n")
    return solver


def execute(command, case, logname):
    print(f"Executando {command[0]} — {case / logname}", flush=True)
    if command[0] != "gmsh" and not shutil.which(command[0]) and shutil.which("openfoam"):
        command = ["openfoam", *command]
    with (case / logname).open("w") as log:
        result = subprocess.run([str(arg) for arg in command], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = "\n".join((case / logname).read_text(errors="replace").splitlines()[-18:])
        raise RuntimeError(f"Falha em {logname}:\n{tail}")


def last_row(path):
    rows = [line.split() for line in path.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    return [float(v) for v in rows[-1]] if rows else []


def report(case, c):
    log = (case / "log.solver").read_text(errors="replace")
    residuals, outer_residuals = {}, {}
    # SIMPLE controla a convergência pelo primeiro solve de cada campo na
    # iteração externa; o último solve de pressão pode ter resíduo muito menor.
    blocks = re.split(r"(?m)^Time = ", log)
    last_block = next((block for block in reversed(blocks) if "Solving for Ux" in block), "")
    for field in ("Ux", "Uy", "p"):
        pattern = r"Solving for " + field + r", Initial residual = ([\d.eE+-]+)"
        values = re.findall(pattern, log)
        residuals[field] = float(values[-1]) if values else None
        first = re.search(pattern, last_block)
        outer_residuals[field] = float(first[1]) if first else None
    times = re.findall(r"^Time = ([\d.eE+-]+)", log, re.M)
    finished = "\nEnd\n" in log and bool(times)
    if c["mode"] == "transient":
        steps = re.findall(r"^deltaT = ([\d.eE+-]+)", log, re.M)
        final_dt = float(steps[-1]) if steps else c["delta_t"]
        # OpenFOAM encerra quando falta menos de meio passo para endTime.
        finished = finished and float(times[-1]) >= c["end_time"] - 0.51 * final_dt - 1e-8
    simple_converged = "SIMPLE solution converged" in log
    data = {"completed": finished, "mode": c["mode"], "reynolds": c["reynolds"],
            "last_time_or_iteration": float(times[-1]) if times else None,
            "steady_converged": simple_converged if c["mode"] == "steady" else None,
            "last_linear_initial_residuals": residuals,
            "last_outer_initial_residuals": outer_residuals,
            "physically_validated": False}
    flux = {}
    for patch in ("inlet", "outlet"):
        paths = sorted((case / "postProcessing" / f"flux_{patch}").glob("*/surfaceFieldValue.dat"))
        if paths:
            flux[patch] = last_row(paths[-1])[-1]
    if len(flux) == 2:
        data["volume_flux"] = flux
        data["relative_mass_imbalance"] = abs(sum(flux.values())) / max(abs(flux["inlet"]), 1e-30)
    coeff = sorted((case / "postProcessing/coefficients").glob("*/coefficient.dat"))
    if coeff:
        data["force_coefficients_file"] = str(coeff[-1].relative_to(case))
    (case / "resumo.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(json.dumps(data, indent=2), flush=True)
    if not finished or (c["mode"] == "steady" and not simple_converged):
        raise RuntimeError("Execução sem término/convergência confirmados. Consulte log.solver e resumo.json")
    if "relative_mass_imbalance" not in data or data["relative_mass_imbalance"] > 1e-4:
        raise RuntimeError("Balanço de massa ausente ou erro relativo > 1e-4; confira resumo.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "parametros.json")
    p.add_argument("--re", type=float, help="Re baseado na velocidade média e diâmetro")
    p.add_argument("--mode", choices=("steady", "transient"))
    p.add_argument("--mesh-scale", type=float, default=1, help="Multiplica os tamanhos de célula; 0.5 refina")
    p.add_argument("--end-time", type=float, help="Tempo final em segundos, modo transiente")
    p.add_argument("--case", type=Path, help="Pasta nova para esta execução")
    p.add_argument("--prepare-only", action="store_true", help="Só escreve o caso")
    args = p.parse_args()
    c = json.loads(args.config.read_text())
    for key, value in (("reynolds", args.re), ("mode", args.mode), ("end_time", args.end_time)):
        if value is not None:
            c[key] = value
    if not math.isfinite(args.mesh_scale) or args.mesh_scale <= 0:
        p.error("mesh-scale precisa ser positivo finito")
    for key in ("mesh_far", "mesh_cylinder"):
        c[key] *= args.mesh_scale
    validate(c)
    case = (args.case or ROOT / "cases" / f"re{c['reynolds']:g}_{c['mode']}").resolve()
    case.mkdir(parents=True, exist_ok=False)
    solver = write_case(case, c)
    print(f"Re={c['reynolds']:g}; nu={c['mean_velocity']*c['diameter']/c['reynolds']:.8g} m²/s; caso={case}", flush=True)
    if args.prepare_only:
        return
    execute(["gmsh", "-3", case / "mesh/cylinder.geo", "-format", "msh2", "-o", case / "mesh/cylinder.msh"], case, "log.gmsh")
    execute(["gmshToFoam", "-case", case, case / "mesh/cylinder.msh"], case, "log.gmshToFoam")
    boundary = case / "constant/polyMesh/boundary"
    text = boundary.read_text()
    for patch in ("frontAndBack", "walls", "cylinder"):
        kind = "empty" if patch == "frontAndBack" else "wall"
        text, n = re.subn(r"(\b" + patch + r"\s*\{[^{}]*?\btype\s+)\w+(;)", rf"\g<1>{kind}\2", text)
        if n != 1:
            raise RuntimeError(f"Patch ausente/duplicado: {patch}")
    boundary.write_text(text)
    execute(["checkMesh", "-case", case, "-allGeometry", "-allTopology"], case, "log.checkMesh")
    if "Mesh OK." not in (case / "log.checkMesh").read_text():
        raise RuntimeError("checkMesh não aprovou a malha. Consulte log.checkMesh")
    execute([solver, "-case", case], case, "log.solver")
    report(case, c)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(str(error))
