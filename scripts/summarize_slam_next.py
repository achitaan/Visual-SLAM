"""Summarize saved campaign evidence; never runs or tunes the estimator."""
import argparse
import csv
import json
from pathlib import Path
import sys
import hashlib
from collections import Counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from kitti import load_poses_txt


def rpe(reference, poses):
    """Consecutive-frame SE3 relative error, including held frames."""
    a = np.linalg.inv(reference[:-1]) @ reference[1:]
    b = np.linalg.inv(poses[:-1]) @ poses[1:]
    error = np.linalg.inv(a) @ b
    translation = np.linalg.norm(error[:, :3, 3], axis=1)
    angles = np.arccos(np.clip((np.trace(error[:, :3, :3], axis1=1, axis2=2)-1)/2, -1, 1))
    return {'rpe_1frame_translation_rmse_m': float(np.sqrt(np.mean(translation**2))),
            'rpe_1frame_rotation_rmse_deg': float(np.degrees(np.sqrt(np.mean(angles**2))))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('campaign', type=Path)
    parser.add_argument('--poses-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--historical-control-root', type=Path,
                        help='Verified full controls; correctness only, never paired timing')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ledger = json.loads((args.campaign/'runs.json').read_text())
    rows, details = [], []
    for case in ledger:
        if case['status'] != 'completed':
            continue
        folder = args.campaign / case['name']
        evaluation = json.loads((folder/'evaluation.json').read_text())
        run = json.loads((folder/'run.json').read_text())
        poses = np.asarray(load_poses_txt(folder/'poses.txt'))
        online = np.asarray(load_poses_txt(folder/'online-poses.txt'))
        reference = np.asarray(load_poses_txt(args.poses_root/(case['sequence']+'.txt')))[:len(poses)]
        if len(poses) != evaluation['frames'] or len(run['tracking']) != len(poses):
            raise ValueError('Incomplete original-frame coverage: '+case['name'])
        row = {k: case[k] for k in ('name', 'arm', 'sequence', 'frames', 'seed')}
        row.update(coverage=evaluation['coverage'], elapsed_s=evaluation['elapsed_s'],
                   whole_case_s=case['elapsed_s'], fps=evaluation['processing_fps'],
                   whole_case_fps=len(poses) / case['elapsed_s'],
                   peak_memory_mb=evaluation['peak_memory_mb'], lost_frames=evaluation['lost_frames'])
        row.update(evaluation['metrics'])
        row.update({'online_'+k:v for k,v in evaluation['online_metrics'].items()})
        row.update(rpe(reference, poses))
        row.update({'online_'+k:v for k,v in rpe(reference, online).items()})
        row.update({'pose_'+k+'_ms':v for k,v in evaluation.get('pose_latency',{}).get('publication_ms',{}).items()})
        ba = [b for b in run['bundle_adjustment'] if b.get('reason') != 'background_pending']
        row.update(ba_requests=len(ba), ba_applied=sum(bool(b.get('applied')) for b in ba),
                   ba_discarded=sum(bool(b.get('discarded')) for b in ba))
        extra = {'name':case['name'], 'ba_reasons':dict(Counter(b.get('reason','accepted') for b in ba)),
                 'selection_reasons':dict(Counter(b['selection'].get('reason') or 'ready'
                                                for b in ba if 'selection' in b)),
                 'pose_sources':dict(Counter(t.get('pose_source','missing') for t in run['tracking'])),
                 'states':evaluation['states'], 'command':case['command'],
                 'source_unchanged':case['source_unchanged']}
        for key in ('snapshot_bytes','snapshot_lock_seconds','commit_lock_seconds','correction_age_seconds','queue_seconds'):
            vals = [b[key] for b in ba if key in b]
            extra[key] = {'max':max(vals), 'median':float(np.median(vals))} if vals else None
        control = args.campaign/f"control-{case['sequence']}-{case['frames']}-s{case['seed']}"
        if case.get('repeat') is not None:
            control = args.campaign/f"control-{case['sequence']}-{case['frames']}-s{case['seed']}-r{case['repeat']}"
        if not control.exists() and args.historical_control_root is not None and evaluation['coverage']=='full':
            archived=args.historical_control_root/f"owned_value_full_candidate_{case['sequence']}_seed{case['seed']}"
            if archived.exists():
                saved=json.loads((archived/'evaluation.json').read_text())
                if saved['coverage']!='full' or saved['frames']!=len(poses):
                    raise ValueError('Historical control coverage mismatch')
                for name,digest in saved['source_sha256'].items():
                    if hashlib.sha256((archived/'source'/name).read_bytes()).hexdigest()!=digest:
                        raise ValueError('Historical source archive mismatch: '+name)
                control=archived
                extra['historical_control_for_accuracy_only']=str(archived.resolve())
        if control.exists():
            control_run = json.loads((control/'run.json').read_text())
            extra['exact_final_poses'] = np.array_equal(poses, np.asarray(load_poses_txt(control/'poses.txt')))
            extra['exact_online_poses'] = np.array_equal(online, np.asarray(load_poses_txt(control/'online-poses.txt')))
            extra['same_sparse_point_count'] = run['sparse_points'] == control_run['sparse_points']
            extra['exact_sparse_export'] = (folder/'sparse.ply').read_bytes() == (control/'sparse.ply').read_bytes()
            extra['exact_tracking'] = run['tracking'] == control_run['tracking']
            extra['exact_ba_acceptance'] = [(b['frame'],b.get('applied'),b.get('reason')) for b in ba] == [
                (b['frame'],b.get('applied'),b.get('reason')) for b in control_run['bundle_adjustment']]
        selection_arm = {'connected':'recent_budgeted', 'connected12':'recent12'}.get(case['arm'])
        if selection_arm:
            matched = args.campaign/f"{selection_arm}-{case['sequence']}-{case['frames']}-s{case['seed']}"
            if (matched/'evaluation.json').exists():
                matched_evaluation = json.loads((matched/'evaluation.json').read_text())
                matched_run = json.loads((matched/'run.json').read_text())
                extra['matched_selection_control'] = matched.name
                extra['matched_selection_metrics'] = matched_evaluation['metrics']
                extra['same_selected_keyframes_as_matched'] = [
                    (b['frame'], b.get('selection', {}).get('selected_ids')) for b in ba] == [
                    (b['frame'], b.get('selection', {}).get('selected_ids'))
                    for b in matched_run['bundle_adjustment']]
                extra['exact_matched_selection_poses'] = np.array_equal(
                    poses, np.asarray(load_poses_txt(matched/'poses.txt')))
        rows.append(row)
        details.append(extra)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (args.output/'comparisons.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    (args.output/'comparisons.json').write_text(json.dumps({'rows':rows,'details':details},indent=2))
    # SVG needs no additional plotting dependency and remains a standalone artifact.
    for sequence,frames in sorted({(r['sequence'],r['frames']) for r in rows}):
        selected=[r for r in rows if r['sequence']==sequence and r['frames']==frames]
        height=70+len(selected)*28
        maximum=max(r['whole_case_s'] for r in selected)
        parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" viewBox="0 0 1000 {height}">',
               '<rect width="100%" height="100%" fill="white"/>',
               f'<text x="20" y="24" font-family="sans-serif" font-size="17">KITTI {sequence} / {frames} frames: whole-case seconds; labels show aligned ATE (m)</text>']
        for i,row in enumerate(selected):
            y=52+i*28; width=550*row['whole_case_s']/maximum
            color='#3975ac' if row['arm']=='control' else '#d38a31'
            parts.extend([f'<text x="15" y="{y+14}" font-family="monospace" font-size="12">{row["name"]}</text>',
                          f'<rect x="270" y="{y}" width="{width:.2f}" height="19" fill="{color}"/>',
                          f'<text x="{280+width:.2f}" y="{y+14}" font-family="sans-serif" font-size="12">{row["whole_case_s"]:.1f}s / {row["ate_rmse_m"]:.3f}m</text>'])
        parts.append('</svg>');(args.output/f'comparison-{sequence}-{frames}.svg').write_text('\n'.join(parts))
    print(json.dumps({'completed_cases':len(rows),'output':str(args.output)}))


if __name__ == '__main__':
    main()
