"""Tests of CFD orchestration only; no artificial fixture is exported as real CFD."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from cfd.campaign import run_case,inspect_case,approved
from cfd.mesh import geometry
from utils.openfoam_io import export_case
from utils.config import load


def config():
    c=json.loads(Path('configs/openfoam_template.json').read_text())
    c.update(load()['problem']['geometry']);return c


def test_case_prepare_re50_and_fingerprint(tmp_path):
    c=config();c['reynolds']=50
    case=tmp_path/'case'
    assert inspect_case(case)['state']=='not_created'
    assert run_case(case,c,True)['state']=='prepared'
    assert run_case(case,c,True)['state']=='prepared'
    assert '0.0004' in (case/'constant/transportProperties').read_text()
    changed=deepcopy(c);changed['mesh_far']*=.9
    with pytest.raises(ValueError,match='fingerprint'):run_case(case,changed,True)
    (case/'0/p').write_text('changed')
    with pytest.raises(ValueError,match='fingerprint'):run_case(case,c,True)


def test_unmanaged_case_and_refuse_unapproved_export(tmp_path):
    old=tmp_path/'old';old.mkdir()
    with pytest.raises(ValueError,match='unmanaged'):run_case(old,config(),True)
    case=tmp_path/'new';run_case(case,config(),True)
    (case/'resumo.json').write_text(json.dumps({'completed':True,'steady_converged':True}))
    assert inspect_case(case)['state']=='numerically_converged_unvalidated'
    assert not approved(case)
    with pytest.raises(ValueError,match='approval'):export_case(case,tmp_path/'never.npz',20)
    assert not (tmp_path/'never.npz').exists()


def test_wake_box_and_boundary_names():
    text=geometry(config())
    assert 'Background Field = 1' in text
    assert 'Field[1].VIn = 0.008' in text
    for patch in ('inlet','outlet','walls','cylinder','frontAndBack'):
        assert f'Physical Surface("{patch}")' in text


def test_single_cfd_entrypoint_status_config(tmp_path):
    import yaml
    from run_cfd import main
    cfg=tmp_path/'campaign.yaml'
    cfg.write_text(yaml.safe_dump({'campaign':{'action':'run','case_root':str(tmp_path/'cases'),'re':[10,50]}}))
    main(['--config',str(cfg),'--status'])
    report=json.loads((tmp_path/'cases/campaign_report.json').read_text())
    assert [r['state'] for r in report['cases']]==['not_created','not_created']


def test_exhausted_budget_never_overwrites_solver_log(tmp_path):
    c=config();case=tmp_path/'case';run_case(case,c,True)
    (case/'8000').mkdir();(case/'8000/U').touch();(case/'8000/p').touch()
    (case/'log.solver').write_text('original solver result')
    path=case/'campaign.json';state=json.loads(path.read_text());state['completed_stages']=['gmsh','convert','checkMesh']
    path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError,match='budget exhausted'):run_case(case,c)
    assert (case/'log.solver').read_text()=='original solver result'
