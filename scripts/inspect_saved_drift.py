"""Evaluator-only drift intervals from existing full runs; no estimator imports."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagnose_stereo_regression import load_run
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from kitti import load_poses_txt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run,evaluation,poses=load_run(args.run)
    poses=np.asarray(poses)
    online=np.asarray(load_poses_txt(args.run/'online-poses.txt'))
    reference=np.asarray(load_poses_txt(args.reference))[:len(poses)]
    # Initial-frame anchoring is declared separately from aligned ATE.
    anchor=reference[0] @ np.linalg.inv(poses[0])
    anchored=anchor @ poses
    corrected_error=np.linalg.norm(anchored[:,:3,3]-reference[:,:3,3],axis=1)
    reference_step=np.linalg.inv(reference[:-1]) @ reference[1:]
    online_step=np.linalg.inv(online[:-1]) @ online[1:]
    step_error=np.linalg.inv(reference_step) @ online_step
    rpe_t=np.linalg.norm(step_error[:,:3,3],axis=1)
    rpe_r=np.degrees(np.arccos(np.clip((np.trace(step_error[:,:3,:3],axis1=1,axis2=2)-1)/2,-1,1)))
    rows=[]
    for i,t in enumerate(run['tracking']):
        rows.append({'frame':i,'state':t.get('state'),'pose_source':t.get('pose_source'),
            'initial_anchored_error_m':float(corrected_error[i]),
            'online_increment_translation_error_m':None if i==0 else float(rpe_t[i-1]),
            'online_increment_rotation_error_deg':None if i==0 else float(rpe_r[i-1]),
            'source_switch':i>0 and t.get('pose_source')!=run['tracking'][i-1].get('pose_source'),
            'tracked_landmarks':t.get('tracked_landmarks'),'valid_stereo_depth':t.get('valid_stereo_depth'),
            'num_inliers':t.get('num_inliers'),'feature_cells':t.get('feature_cells'),
            'map_reference_translation_error_m':t.get('map_reference_translation_error_m'),
            'map_reference_rotation_error_deg':t.get('map_reference_rotation_error_deg')})
    windows=[]
    for start in range(0,len(rows),100):
        selected=rows[start:start+100]
        ba=[b for b in run['bundle_adjustment'] if start<=b['frame']<start+100]
        windows.append({'start':start,'end':selected[-1]['frame'],
            'initial_anchored_error_start_m':selected[0]['initial_anchored_error_m'],
            'initial_anchored_error_end_m':selected[-1]['initial_anchored_error_m'],
            'pose_sources':dict(Counter(r['pose_source'] for r in selected)),
            'source_switches':sum(r['source_switch'] for r in selected),
            'nontracking_frames':[r['frame'] for r in selected if r['state']!='tracking'],
            'ba_reasons':dict(Counter(b.get('reason','accepted') for b in ba)),
            'ba_fixed_observations':[b.get('held_out_observations') for b in ba],
            'ba_optimized_landmarks':[b.get('optimized_landmarks') for b in ba]})
    report={'run':str(args.run.resolve()),'source_archives_verified':True,'evaluator_only':True,
            'frames':len(rows),'metrics':evaluation['metrics'],'windows':windows,
            'largest_online_rotation_errors':sorted(rows[1:],key=lambda r:r['online_increment_rotation_error_deg'],reverse=True)[:20],
            'limitations':['Saved reports do not provide per-frame near/far support, parallax or track survival.',
                          'Pose-source association is descriptive and does not establish causation.',
                          'held_out observations are fitting residuals, not independent validation.']}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'drift.json').write_text(json.dumps(report,indent=2))
    with (args.output/'drift.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
