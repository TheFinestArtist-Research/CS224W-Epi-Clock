#!/usr/bin/env python3
"""Gate E7 rotations 1/2 on complete exact rotation-zero parity with E4.

No model imports, fitting or result changes. Portable gate.json binds artifacts
by SHA256, with original audited paths and explicit r0/e4 relocation roots.
A gate is not permission to launch an unagreed experiment. Missing historical
weights, bases and fitting-row metadata cannot be retrospectively verified.

Required CLI inputs: RUN --e4-run E4_RUN --e4-audit E4_AUDIT_JSON
--e4-manifest E4_ANALYSIS_MANIFEST --expected-e4-manifest-sha256 SHA
--launcher-status R0_STATUS_JSON --source-manifest E7_SOURCE_MANIFEST
--expected-script-sha256 REVIEWED_E7_SHA --output-dir NEW_AUDIT_DIR.
The historical E4 manifest pin is
ddac95f4a4f1d25a7a482ac8d69e5a55b84d49deec0000c205cd0003a5525354.

Minimal portable gate contract (schema e7-r0-e4-parity-v1):
  status='passed', valid=true, stage='r0'; axes seed=['0','1','2'],
  fold=['0',...,'4'], rotation=['0']; nine unchanged E4 arms;
  coverage={units:15, arm_units:135, prediction_rows:133191};
  source={script_sha256, source_sha256:<bare project filename -> full SHA>,
          e4_script_sha256, selection_metric_ac_sha256, proposal_sha256,
          launcher_sha256}; environment=<recorded r0 runtime>; budget=<shared
          3600-second cap, elapsed r0 seconds, remainder and launcher deadline>;
  checks=<all nine named boolean checks emitted below, each true>;
  artifacts=[{scope:r0|e4|evidence, relative_path, audited_path, sha256,
              size_bytes}, ...]; parity=<compared, excluded and unavailable
              historical fields>; auditor_source_sha256=<this audit/helpers>.
The runner pins gate.json with --r0-parity-sha256, supplies explicit --r0-run
and --e4-run roots, resolves evidence relative to gate.json's directory, and
checks all artifact/source/runtime bindings before loading project data.
Evidence files are copied byte-for-byte into evidence/; audited_path records
the original location but never acts as an implicit relocation fallback.
The gate is written last. A failed audit emits no passing gate.
"""
import argparse
import csv
import datetime as dt
import hashlib
import itertools
import json
from pathlib import Path
import re
import shlex
import sys

import analyze_run
import audit_e2
import audit_e3
import audit_e4
from analyze_run import AuditError, REPO, audit, guard_path, load_inputs, number, require, token, write_csv
from audit_e2 import ENET_ARMS, indexed_predictions
from audit_e3 import integer, unit_index

SCHEMA = 'e7-r0-e4-parity-v1'
E4_SHA = '4fbf81be6f7afd4e4e28cb8dde183c9e99ce150b6c17e1315522f8fbca62d786'
E2_SHA = 'acb5263090eb0cac9fddf38533075c5c8542fe8e67a50f58de0235a5aaf4c8cd'
PROPOSAL_SHA = '904594b04f4497a8b4ecfd107ac7200fe2818c42f4ac8b876158806c64b36e26'
ARMS = ENET_ARMS + tuple(f'{trajectory}__sel_{selector}'
                        for trajectory in ('mlp_S', 'mlp_S_pc_out', 'mlp_S_pc_in')
                        for selector in ('pooled', 'cohort'))
AXES = {'seed': ['0','1','2'], 'fold': ['0','1','2','3','4'], 'rotation': ['0']}
PREDICTION_ROWS = 133191
E4_FILES = ('config.json', 'predictions.csv.gz', 'units.csv', 'summary.csv')
R0_FILES = E4_FILES + ('paired.csv', 'memberships.jsonl', 'partitions.jsonl')
EXCLUDED = {'fit_s': 'Wall-clock duration is not scientific parity metadata.',
            'rp_out_var_explained_frac': 'Random projection is omitted from E7 by design.',
            'rp_seed': 'Random projection is omitted from E7 by design.'}
UNAVAILABLE = {
    'initial_state_sha256': 'E4 saved seeds and synthetic checks, not per-unit initial-weight hashes.',
    'fit_rows_sha256': 'E4 saved fitting counts, not ordered fitting-row hashes.',
    'val_rows_sha256': 'E4 saved validation counts, not ordered validation-row hashes.',
    'score_rows_sha256': 'E4 saved no ordered hash; scoring SampleID/cohort/age membership is directly compared.',
    'screen_cpg_sha256': 'E4 saved S/O hashes, not a separate ordered full-screen hash.',
    'crossfit_sha256': 'E4 did not save fitting crossfit-mask hashes.',
    'y_mean': 'E4 did not save per-unit transformed-target means.',
    'y_sd': 'E4 did not save per-unit transformed-target scales.',
    'row_group_assignment': 'E4 did not save ordered fitting/validation row/group membership.',
    'projection_bases_and_statistics': 'E4 saved hash prefixes and diagnostics, not bases or fitted centers/scales.',
}


def sha(value, label):
    """Require a full lowercase SHA256 digest."""
    require(isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
            f'Invalid SHA256 for {label}.')
    return value


def safe_file(path, root=None):
    """Refuse closed paths, symlinks, escapes, nonfiles and unstable reads."""
    path = Path(path).absolute()
    guard_path(path)
    require(not any(p.is_symlink() for p in (path, *path.parents)), f'Symlink refused: {path}')
    if root is not None:
        require(path.parent == Path(root).absolute(), f'Artifact escapes declared root: {path}')
    require(path.is_file(), f'Missing bound artifact: {path}')
    before = path.stat()
    raw = path.read_bytes()
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f'Artifact changed while reading: {path}')
    return raw, {'audited_path': str(path), 'sha256': hashlib.sha256(raw).hexdigest(), 'size_bytes': len(raw)}


def json_file(path):
    """Read a guarded JSON object and content descriptor."""
    raw, descriptor = safe_file(path)
    value = json.loads(raw)
    require(isinstance(value, dict), f'Expected JSON object: {path}')
    return value, descriptor


def artifact_set(root, names, scope):
    """Hash an explicit allowlist; never enumerate arbitrary run files."""
    root = Path(root).absolute()
    guard_path(root)
    require(len(set(names)) == len(names), 'Duplicate artifact names.')
    require(all(Path(n).name == n and n not in ('', '.', '..') for n in names), 'Unsafe artifact filename.')
    return [dict(safe_file(root / name, root)[1], scope=scope, relative_path=name) for name in names]


def recheck_artifacts(artifacts):
    """Detect changes throughout the audit, not only within a single read."""
    for item in artifacts:
        now = safe_file(item['audited_path'])[1]
        require(all(now[key] == item[key] for key in now), f"Artifact changed: {item['audited_path']}")


def complete_config(config):
    """Require full r0 completion and scope before opening its scores."""
    require(config.get('status') == 'complete', 'E7 r0 incomplete; scores remain unread.')
    require(config.get('stage') == 'r0', 'Expected rotation-zero stage.')
    for field, expected in (('seeds',[0,1,2]), ('folds',list(range(5))), ('rotations',[0])):
        require(config.get(field) == expected and all(type(v) is int for v in config[field]),
                f'Wrong r0 {field}; all 15 units required.')
    for field in ('arms', 'output_arms'):
        require(config.get(field) == list(ARMS), f'Wrong retained E4 arms: {field}.')
    require(integer(config.get('k'), 'k') == 2000 and integer(config.get('rank_q'), 'rank_q') == 16,
            'Frozen panel size/rank changed.')
    require(config.get('proposal_sha256') == PROPOSAL_SHA, 'Wrong E7 proposal pin.')
    for field, expected in (('svd_blas_threads',4),('fitting_record_count',135),('ensemble_record_count',0),
                            ('completed_arm_units',135),('prediction_rows',PREDICTION_ROWS)):
        require(integer(config.get(field),field) == expected, f'Wrong completed r0 {field}.')


def exact_value(left, right, field):
    """Compare numeric metadata exactly, otherwise compare text exactly."""
    if left == '' or right == '':
        return left == right
    if field in ('chosen_converged', 'index_changed_vs_mse', 'epoch_changed'):
        return audit_e4.boolean(left, field) == audit_e4.boolean(right, field)
    try:
        lhs, rhs = float(left), float(right)
    except (TypeError, ValueError):
        return left == right
    return number(lhs, field) == number(rhs, field)


def parity_checks(tables, reference_tables):
    """Require all retained predictions and saved historical metadata fields."""
    predicted, historical = indexed_predictions(tables[0]), indexed_predictions(reference_tables[0])
    current, previous = unit_index(tables[1]), unit_index(reference_tables[1])
    keys = set(itertools.product(ARMS, AXES['seed'], AXES['fold']))
    require(set(current) == keys and set(predicted) == keys, 'Wrong r0 arm/unit coverage.')
    predictions, metadata = [], []
    fields = sorted(set(reference_tables[1][0]) - {'seed','fold','arm'} - set(EXCLUDED))
    require(all(set(r) == set(reference_tables[1][0]) for r in reference_tables[1]), 'Inconsistent E4 unit schema.')
    for key in sorted(keys):
        require(key in previous and key in historical, f'Missing E4 reference: {key}')
        left, right = predicted[key], historical[key]
        require(set(left) == set(right), f'E4/r0 sample membership differs: {key}')
        for sample in left:
            lrow, rrow = left[sample], right[sample]
            require(lrow['cohort'] == rrow['cohort'] and number(lrow['age'],'age') == number(rrow['age'],'age'),
                    f'E4/r0 sample metadata differs: {key}, {sample}')
            require(number(lrow['pred'],'prediction') == number(rrow['pred'],'prediction'),
                    f'E4/r0 prediction differs: {key}, {sample}')
        predictions.append(dict(zip(('arm','seed','fold'),key), matched_rows=len(left), exact_match=True))
        for field in fields:
            require(field in current[key], f'Historical metadata missing from r0: {field} in {key}')
            require(exact_value(current[key][field],previous[key][field],field), f'E4/r0 metadata differs: {field} in {key}')
            metadata.append(dict(zip(('arm','seed','fold'),key), field=field,
                                 e7_value=current[key][field],e4_value=previous[key][field],exact_match=True))
    return {'valid':True,'predictions':predictions,'metadata':metadata,'compared_fields':fields,
            'excluded_historical_fields':EXCLUDED,'historically_unavailable':UNAVAILABLE,
            'exactness':'Exact finite numeric values/text; no prediction or metadata tolerance. CSV formatting may differ.'}


def reference_checks(config, tables, previous_audit, manifest, artifacts, expected_manifest):
    """Bind the completed E4 audit to the historical result artifact bytes."""
    lookup = {(a['scope'], a['relative_path']):a for a in artifacts}
    m = lookup['evidence','evidence/e4_manifest.json']
    require(m['sha256'] == sha(expected_manifest,'E4 manifest pin'), 'Wrong reviewed E4 manifest.')
    require(manifest.get('source_sha256') == E4_SHA and manifest.get('selection_metric_sha256') == E2_SHA,
            'Wrong E4 lineage in reference manifest.')
    require(manifest.get('audit_sha256') == lookup['evidence','evidence/e4_audit.json']['sha256'],
            'Stale or substituted E4 audit.')
    require(manifest.get('input_sha256') == {name:lookup['e4',name]['sha256'] for name in E4_FILES},
            'E4 artifacts differ from the completed analysis manifest.')
    require(previous_audit.get('valid') is True and previous_audit.get('expected_units') == 15
            and previous_audit.get('validated_arm_units') == 165, 'E4 reference audit incomplete or failed.')
    require(previous_audit.get('axes') == {k:v for k,v in AXES.items() if k != 'rotation'}, 'Wrong E4 audit axes.')
    require(previous_audit.get('arms') == list(audit_e4.EXPECTED_ARMS), 'Wrong E4 audit arms.')
    pins = previous_audit.get('source_hash_checks',{})
    require(pins.get('valid') is True and pins.get('e4_script_sha256') == E4_SHA
            and pins.get('selection_metric_ac_sha256') == E2_SHA, 'Wrong E4 audit source pins.')
    require(previous_audit.get('structure_checks',{}).get('valid') is True
            and previous_audit.get('e2_reference_checks',{}).get('valid') is True, 'E4 structure/reference audit failed.')
    require(config.get('script_sha256') == E4_SHA and config.get('selection_metric_ac_sha256') == E2_SHA,
            'Wrong E4 result source pins.')
    audit_e4.config_checks(config)
    report, _, _ = audit(config,tables,overrides={'arms':list(audit_e4.EXPECTED_ARMS)})
    structure = audit_e4.structure_checks(config,tables)
    require(report['prediction_rows'] == previous_audit['prediction_rows'] == manifest.get('prediction_rows') == 162789,
            'E4 reference prediction counts disagree.')
    return {'valid':True,'prediction_rows':report['prediction_rows'],'arm_units':165,
            'metric_checks_repeated':True,'structure_checks_repeated':structure['valid']}


def source_checks(config, manifest, expected_script):
    """Require independent launch pins and a matching complete source manifest."""
    expected_script = sha(expected_script,'E7 script pin')
    require(config.get('script_sha256') == expected_script, 'E7 script differs from reviewed pin.')
    require(config.get('e4_script_sha256') == E4_SHA and config.get('selection_metric_ac_sha256') == E2_SHA,
            'E7 config lineage fields disagree with the frozen E4/E2 sources.')
    sources = config.get('source_sha256')
    require(isinstance(sources,dict) and bool(sources), 'Missing E7 dependency map.')
    for name,digest in sources.items():
        require(isinstance(name,str) and Path(name).name == name and name.endswith('.py'), 'Unsafe source dependency name.')
        sha(digest,name)
    required = {'rotation_stability_codex_ac.py':expected_script,
                'outside_pc_context_ac.py':E4_SHA,'selection_metric_ac.py':E2_SHA}
    require(all(sources.get(k) == v for k,v in required.items()), 'E7 source lineage mismatch.')
    require({'train_gnn.py','gnn_models.py','gcn_subset_controls_ac.py','enet_gpu.py'}.issubset(sources),
            'Critical E7 dependencies missing.')
    files = manifest.get('files')
    require(isinstance(files,dict), 'Missing source-manifest files.')
    require(all(files.get('src/'+k) == v for k,v in sources.items()), 'E7 dependency/source-manifest mismatch.')
    sha(manifest.get('launcher_sha256'),'launcher source')
    return {'script_sha256':expected_script,'source_sha256':sources,
            'e4_script_sha256':E4_SHA,'selection_metric_ac_sha256':E2_SHA,'proposal_sha256':PROPOSAL_SHA,
            'launcher_sha256':manifest['launcher_sha256']}


def launcher_checks(status, config):
    """Require successful launcher completion for the recorded r0 invocation."""
    require(status.get('state') == 'completed' and type(status.get('returncode')) is int and status['returncode'] == 0
            and status.get('timed_out') is False, 'Launcher did not complete successfully.')
    require(number(status.get('elapsed_seconds'),'elapsed seconds') >= 0, 'Negative elapsed time.')
    command = status.get('command')
    require(isinstance(command,list) and all(isinstance(x,str) for x in command), 'Invalid launcher command.')
    stored = config.get('command')
    stored = shlex.split(stored) if isinstance(stored,str) else stored
    require(isinstance(stored,list), 'Missing E7 invocation.')
    # Python's -u is consumed before sys.argv; the launcher's argv retains it.
    normalized = lambda xs: [x for i,x in enumerate(xs) if not (i == 1 and x == '-u')]
    require(normalized(command) == normalized(stored), 'Launcher/config command mismatch.')
    for flag,value in (('--stage','r0'),('--out-tag',config.get('out_tag'))):
        require(command.count(flag) == 1 and command.index(flag)+1 < len(command)
                and command[command.index(flag)+1] == value, f'Wrong launcher {flag}.')
    for field in ('started_at','finished_at'):
        require(isinstance(status.get(field),str), f'Missing launcher {field}.')
        dt.datetime.fromisoformat(status[field].replace('Z','+00:00'))
    require(isinstance(status.get('deadline'),str), 'Launcher deadline is missing.')
    deadline = dt.datetime.fromisoformat(status['deadline'].replace('Z','+00:00'))
    require(deadline.tzinfo is not None, 'Launcher deadline needs an explicit timezone.')
    return {'valid':True,'state':'completed','returncode':0,'timed_out':False,
            'elapsed_seconds':status['elapsed_seconds'],'command_matches':True}


def auditor_hashes():
    """Record this independent auditor and all imported local audit helpers."""
    modules = (analyze_run,audit_e2,audit_e3,audit_e4)
    paths = [Path(__file__).resolve()] + [Path(m.__file__).resolve() for m in modules]
    return {p.name:safe_file(p)[1]['sha256'] for p in paths}


def read_jsonl(path):
    """Load an explicitly permitted provenance table, requiring object rows."""
    raw, _ = safe_file(path)
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    require(bool(rows) and all(isinstance(row,dict) for row in rows), f'Invalid JSONL: {path}')
    return rows


def build_audit(args):
    """Audit stable completed artifacts and construct an unpublished gate."""
    config, _ = json_file(args.run / 'config.json')
    complete_config(config)  # No score artifacts are read until this succeeds.
    launcher, launcher_file = json_file(args.launcher_status)
    launch_checks = launcher_checks(launcher,config)
    source_manifest, source_file = json_file(args.source_manifest)
    sources = source_checks(config,source_manifest,args.expected_script_sha256)
    old_audit, old_audit_file = json_file(args.e4_audit)
    old_manifest, old_manifest_file = json_file(args.e4_manifest)
    evidence = {
        'r0_launcher_status.json':launcher_file, 'source_manifest.json':source_file,
        'e4_audit.json':old_audit_file, 'e4_manifest.json':old_manifest_file,
    }
    artifacts = artifact_set(args.run,R0_FILES,'r0') + artifact_set(args.e4_run,E4_FILES,'e4')
    artifacts += [dict(item,scope='evidence',relative_path='evidence/'+name) for name,item in evidence.items()]
    run, cfg, tables = load_inputs(args.run)
    ref_run, ref_cfg, ref_tables = load_inputs(args.e4_run)
    require(cfg == config, 'r0 config changed between reads.')
    references = reference_checks(ref_cfg,ref_tables,old_audit,old_manifest,artifacts,args.expected_e4_manifest_sha256)
    report, recomputed, pairs = audit(cfg,tables,overrides={
        'arms':list(ARMS),'seed':[0,1,2],'fold':list(range(5)),'rotation':[0],
    }, references=['mlp_S__sel_pooled','mlp_S__sel_cohort','mlp_S_pc_in__sel_cohort'])
    require(report['axes'] == AXES and report['expected_units'] == 15 and report['validated_arm_units'] == 135,
            'r0 audit did not cover exactly 15 units and nine outputs.')
    require(all(row.get('record_kind') == 'rotation_fit' for row in tables[1]), 'Non-fit record in r0 units.')
    require(all(integer(row.get('validation_group'),'validation group') == 0
                and integer(row.get('scoring_group'),'scoring group') == 1 for row in tables[1]),
            'r0 group metadata differs from frozen partitions.')
    parity = parity_checks(tables,ref_tables)
    membership = membership_checks(read_jsonl(run/'memberships.jsonl'),read_jsonl(run/'partitions.jsonl'),tables)
    require(report['prediction_rows'] == sum(row['matched_rows'] for row in parity['predictions']) == PREDICTION_ROWS,
            'Parity prediction coverage differs from score audit.')
    new_fields = sorted(set(tables[1][0]) - set(ref_tables[1][0]))
    parity['new_fields_absent_from_e4'] = new_fields
    recheck_artifacts(artifacts)
    environment = config.get('environment')
    require(isinstance(environment,dict) and bool(environment), 'Missing r0 environment provenance.')
    report.update(run=str(run),e4_run=str(ref_run),e4_reference=references,launcher_checks=launch_checks,
                  parity=parity,membership_checks=membership,source=sources)
    gate = {
        'schema':SCHEMA,'status':'passed','valid':True,'stage':'r0',
        'created_at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
        'axes':AXES,'arms':list(ARMS),
        'coverage':{'units':15,'arm_units':135,'prediction_rows':report['prediction_rows']},
        'source':sources,'auditor_source_sha256':auditor_hashes(),'environment':environment,
        'budget':{'aggregate_cap_seconds':3600,'r0_elapsed_seconds':launcher['elapsed_seconds'],
                  'remaining_before_other_attempts_seconds':max(0,3600-number(launcher['elapsed_seconds'],'elapsed')),
                  'deadline':launcher['deadline'],
                  'note':'Both stages and any retries share this cap. The sole launcher must subtract other attempts and enforce the earlier of remaining execution budget and session deadline; this gate grants no fresh budget or launch authorization.'},
        'checks':{'r0_complete':True,'launcher_completed':True,'full_15_unit_coverage':True,
                  'exact_e4_predictions':True,'exact_available_e4_metadata':True,
                  'e4_reference_bound':True,'recomputed_scoring_metrics':True,
                  'membership_consistent':True,'all_bound_artifacts_stable':True},
        'artifacts':artifacts,
        'parity':{k:v for k,v in parity.items() if k not in ('predictions','metadata')},
        'limitations':[
            'Historical missing initial weights, bases, fitting statistics and training data are not reconstructed.',
            'New row/CpG hashes establish recorded consistency, not independent data reconstruction or historical E4 parity.',
            'Exact equality concerns saved finite numeric values, not independent runtime reproduction.',
            'All units are overlapping development data; no inference or automatic advancement follows.',
            'This gate is a completion/provenance prerequisite, not authorization for an unagreed launch.',
        ],
    }
    return gate,report,recomputed,pairs


def parse_args():
    """Define explicit completed references and independent launch pins."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--e4-run',type=Path,required=True)
    parser.add_argument('--e4-audit',type=Path,required=True)
    parser.add_argument('--e4-manifest',type=Path,required=True)
    parser.add_argument('--expected-e4-manifest-sha256',required=True)
    parser.add_argument('--launcher-status',type=Path,required=True)
    parser.add_argument('--source-manifest',type=Path,required=True)
    parser.add_argument('--expected-script-sha256',required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    return parser.parse_args()


def main():
    """Write an immutable new audit/evidence bundle; publish gate.json last."""
    args = parse_args()
    try:
        guard_path(args.output_dir)
        require(not args.output_dir.exists() and not args.output_dir.resolve().is_relative_to(REPO/'results'),
                'Choose a new audit directory outside results/.')
        require(not any(p.is_symlink() for p in (args.output_dir.absolute(),*args.output_dir.absolute().parents)),
                'Symlink in output path refused.')
        gate,report,recomputed,pairs = build_audit(args)
        args.output_dir.mkdir(parents=True,exist_ok=False)
        (args.output_dir/'evidence').mkdir()
        for artifact in gate['artifacts']:
            if artifact['scope'] == 'evidence':
                raw,current = safe_file(artifact['audited_path'])
                require(all(current[k] == artifact[k] for k in current), 'Evidence changed before copying.')
                with (args.output_dir/artifact['relative_path']).open('xb') as handle:
                    handle.write(raw)
        for name,rows in (('recomputed_units',recomputed),('paired',pairs),
                          ('e4_prediction_parity',report['parity']['predictions']),
                          ('e4_unit_parity',report['parity']['metadata'])):
            write_csv(args.output_dir/(name+'.csv'),rows)
        with (args.output_dir/'audit.json').open('x') as handle:
            json.dump(report,handle,indent=2,allow_nan=False)
            handle.write('\n')
        recheck_artifacts(gate['artifacts'])
        with (args.output_dir/'gate.json').open('x') as handle:
            json.dump(gate,handle,indent=2,allow_nan=False)
            handle.write('\n')
        gate_sha = safe_file(args.output_dir/'gate.json')[1]['sha256']
        print(json.dumps({'valid':True,'schema':SCHEMA,**gate['coverage'],'gate_sha256':gate_sha,
                          'output_dir':str(args.output_dir.resolve())}))
        return 0
    except (AuditError,OSError,ValueError,KeyError,TypeError,csv.Error) as exc:
        print(json.dumps({'valid':False,'error':str(exc)}),file=sys.stderr)
        return 2


def ordered_hash(values):
    """Recompute the documented ordered-identifier hash without model imports."""
    return hashlib.sha256('\n'.join(map(str,values)).encode()).hexdigest()


def int64_array_hash(values, shape):
    """Recompute the frozen runner's little-endian int64 provenance hash."""
    import struct
    flat = list(values)
    payload = b'int64' + str(shape).encode() + struct.pack('<' + 'q'*len(flat),*flat)
    return hashlib.sha256(payload).hexdigest()


def integer_list(values, label):
    """Require JSON integer indices, excluding booleans and duplicate entries."""
    require(isinstance(values,list) and all(type(v) is int and v >= 0 for v in values), f'Invalid {label}.')
    require(len(values) == len(set(values)), f'Duplicate {label}.')
    return values


def membership_checks(memberships, partitions, tables):
    """Check new r0 provenance internally without claiming missing E4 parity."""
    expected = set(itertools.product(range(3),range(5)))
    part_index, member_index = {}, {}
    for rows,index,label in ((partitions,part_index,'partition'),(memberships,member_index,'membership')):
        for row in rows:
            key = (integer(row.get('seed'),'seed'),integer(row.get('fold'),'fold'))
            require(key not in index, f'Duplicate {label}: {key}')
            index[key] = row
        require(set(index) == expected, f'Incomplete {label} coverage.')
    units, predictions = unit_index(tables[1]), indexed_predictions(tables[0])
    hashes_checked = 0
    for (seed,fold),part in part_index.items():
        member = member_index[seed,fold]
        require(integer(member.get('rotation'),'rotation') == 0, 'Nonzero membership rotation.')
        rows = integer_list(part.get('outer_train_rows'),'outer training indices')
        require(rows == sorted(rows), 'Outer-training indices must retain original order.')
        ids,cohorts,hold = (part.get(k) for k in ('sample_ids','cohorts','hold'))
        require(all(isinstance(v,list) and len(v) == len(rows) for v in (ids,cohorts,hold)), 'Misaligned partitions.')
        require(len(set(ids)) == len(ids) and all(isinstance(v,str) and v for v in ids+cohorts), 'Invalid sample/cohort IDs.')
        require(all(type(v) is int for v in hold) and set(hold) == set(range(6)), 'Wrong six-group partition.')
        by_cohort = {}
        for cohort,group in zip(cohorts,hold):
            require(cohort not in by_cohort or by_cohort[cohort] == group, 'A cohort crosses inner groups.')
            by_cohort[cohort] = group
        row_meta = dict(zip(rows,zip(ids,cohorts)))
        expected_rows = {
            'fit_rows':[r for r,g in zip(rows,hold) if g in (2,3,4,5)],
            'validation_rows':[r for r,g in zip(rows,hold) if g == 0],
            'scoring_rows':[r for r,g in zip(rows,hold) if g == 1],
        }
        for field,wanted in expected_rows.items():
            actual = integer_list(member.get(field),field)
            require(actual == wanted and bool(actual), f'Incorrect frozen {field} membership.')
        screen = member.get('screen_cpgs')
        cols = integer_list(member.get('screen_global_columns'),'screen columns')
        require(isinstance(screen,list) and len(screen) == len(cols) == 2000
                and len(set(screen)) == 2000 and all(isinstance(v,str) and v for v in screen), 'Invalid screen.')
        support = integer_list(member.get('support_positions'),'support positions')
        outside = integer_list(member.get('outside_positions'),'outside positions')
        require(support == sorted(support) and outside == sorted(outside) and not set(support)&set(outside)
                and set(support)|set(outside) == set(range(2000)), 'S/O fail to partition the screen.')
        require(min(len(support),len(outside),len(expected_rows['fit_rows'])-1) >= 16, 'Fixed rank-16 recipe unsupported.')
        cf = member.get('crossfit')
        require(isinstance(cf,list) and len(cf) == len(expected_rows['fit_rows'])
                and all(type(v) is int for v in cf) and set(cf) == set(range(5)), 'Invalid five-part crossfit labels.')
        expected_hashes = {
            'screen_cpg_sha256':ordered_hash(screen),
            'cpg_sha256_S':ordered_hash([screen[i] for i in support])[:16],
            'cpg_sha256_O':ordered_hash([screen[i] for i in outside])[:16],
            'inner_group_sha256':int64_array_hash(itertools.chain.from_iterable(zip(rows,hold)),(len(rows),2)),
            'crossfit_sha256':int64_array_hash(cf,(len(cf),)),
        }
        for field,source in (('fit_rows_sha256','fit_rows'),('val_rows_sha256','validation_rows'),('score_rows_sha256','scoring_rows')):
            expected_hashes[field] = ordered_hash([row_meta[r][0] for r in expected_rows[source]])
        for field,value in expected_hashes.items():
            require(member.get(field) == value, f'Incorrect recorded {field}.')
            hashes_checked += 1
        for field in ('fill_sha256','center_sha256','scale_sha256','alpha_path_sha256'):
            sha(member.get(field),field)
        require(number(member.get('y_sd'),'y_sd') > 0, 'Nonpositive transformed target scale.')
        number(member.get('y_mean'),'y_mean')
        counts = {'n_fit':len(expected_rows['fit_rows']),'n_val':len(expected_rows['validation_rows']),
                  'n_score':len(expected_rows['scoring_rows']),'n_S':len(support),'n_O':len(outside),
                  'n_val_cohorts':len({row_meta[r][1] for r in expected_rows['validation_rows']}),
                  'n_score_cohorts':len({row_meta[r][1] for r in expected_rows['scoring_rows']})}
        require(all(integer(member.get(k),k) == v for k,v in counts.items()), 'Membership counts disagree.')
        shared_fields = set(member) - {'seed','fold','fit_rows','validation_rows','scoring_rows',
                                     'screen_global_columns','screen_cpgs','support_positions','outside_positions','crossfit'}
        base_hashes = set()
        for arm in ARMS:
            key = (arm,str(seed),str(fold))
            row = units[key]
            for field in shared_fields:
                require(field in row and exact_value(row[field],member[field],field), f'Unit/membership {field} mismatch.')
            expected_sc = {row_meta[r][0]:row_meta[r][1] for r in expected_rows['scoring_rows']}
            require({sample:r['cohort'] for sample,r in predictions[key].items()} == expected_sc,
                    'Scoring predictions differ from partition membership.')
            if arm in ENET_ARMS:
                require(row.get('initial_state_sha256') == row.get('initial_base_sha256') == 'not_applicable',
                        'Native EN initialization hashes must be not applicable.')
            else:
                for field in ('initial_state_sha256','initial_base_sha256','selected_state_sha256'):
                    sha(row.get(field),field)
                base_hashes.add(row['initial_base_sha256'])
                if integer(row['best_epoch'],'selected epoch') == -1:
                    require(row['selected_state_sha256'] == row['initial_state_sha256'], 'Epoch -1 weights changed.')
        require(len(base_hashes) == 1, 'Within-rotation base initialization differs across trajectories.')
        for trajectory in ('mlp_S','mlp_S_pc_out','mlp_S_pc_in'):
            left,right = [units[(trajectory+'__sel_'+sel,str(seed),str(fold))] for sel in ('pooled','cohort')]
            require(left['initial_state_sha256'] == right['initial_state_sha256'], 'Selectors have different initial states.')
            if integer(left['best_epoch'],'epoch') == integer(right['best_epoch'],'epoch'):
                require(left['selected_state_sha256'] == right['selected_state_sha256'], 'Same-epoch checkpoint hashes differ.')
    return {'valid':True,'units':15,'recomputed_hashes':hashes_checked,
            'note':'New recorded membership consistency only. Original data, model weights, bases and fitting statistics are not loaded.'}


if __name__ == '__main__':
    raise SystemExit(main())
