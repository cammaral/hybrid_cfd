import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from run_cfd import report

class TestCFDReport(unittest.TestCase):
    def test_outer_pressure_is_first_solve_and_limit_is_not_convergence(self):
        # Log e fluxos artificiais somente para verificar o parser do resumo.
        with tempfile.TemporaryDirectory() as d:
            case=Path(d)
            for name,value in [('inlet',-.001),('outlet',.001)]:
                path=case/'postProcessing'/f'flux_{name}'/'0'
                path.mkdir(parents=True)
                (path/'surfaceFieldValue.dat').write_text(f'# Time sum(phi)\n10 {value}\n')
            log='''Time = 10
smoothSolver: Solving for Ux, Initial residual = 2e-8, Final residual = 1e-10
smoothSolver: Solving for Uy, Initial residual = 3e-8, Final residual = 1e-10
GAMG: Solving for p, Initial residual = 9e-8, Final residual = 1e-10
GAMG: Solving for p, Initial residual = 3e-9, Final residual = 1e-10
SIMPLE solution converged in 10 iterations
End
'''
            (case/'log.solver').write_text(log)
            with contextlib.redirect_stdout(io.StringIO()):report(case,dict(mode='steady',reynolds=20))
            summary=json.loads((case/'resumo.json').read_text())
            self.assertEqual(summary['last_outer_initial_residuals']['p'],9e-8)
            self.assertEqual(summary['last_linear_initial_residuals']['p'],3e-9)
            (case/'log.solver').write_text(log.replace('SIMPLE solution converged in 10 iterations\n',''))
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(RuntimeError):
                report(case,dict(mode='steady',reynolds=20))
