"""Algorithm-independent evaluation of one prediction per frame/object.

Ground truth JSONL: frame_id, object_id, relative_position_m, distance_m,
and eligible (whether this object/frame belongs in the evaluation denominator).
Predictions use the Observation contract; missing/invalid predictions are misses.
Ground-truth files must come from independent scene geometry or annotations.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def indexed(path):
    result={}
    for line in Path(path).read_text().splitlines():
        if not line.strip(): continue
        item=json.loads(line)
        key=(item['frame_id'],item['object_id'])
        if key in result: raise ValueError('Duplicate frame/object: '+str(key))
        result[key]=item
    return result


def summarize(values):
    if not values: return None
    a=np.asarray(values,dtype=float)
    return {'count':len(values),'mean':float(a.mean()),'mae':float(abs(a).mean()),
            'rmse':float(np.sqrt(np.mean(a*a))),'p95_absolute':float(np.quantile(abs(a),.95))}


def evaluate(truth,predictions):
    eligible={k:v for k,v in truth.items() if v.get('eligible',True)}
    hits=0;position_errors=[];distance_errors=[];nees=[];coverage=[];rows=[]
    for key,gt in eligible.items():
        prediction=predictions.get(key)
        if not prediction or not prediction['valid']:
            rows.append({'frame_id':key[0],'object_id':key[1],'detected':False})
            continue
        position=np.asarray(prediction['relative_position_m'],dtype=float)
        actual=np.asarray(gt['relative_position_m'],dtype=float)
        if position.shape!=(3,) or actual.shape!=(3,) or not np.isfinite(position).all() or not np.isfinite(actual).all():
            raise ValueError('Finite 3D positions required: '+str(key))
        error=position-actual
        distance_error=float(prediction['distance_m'])-float(gt['distance_m'])
        if not np.isfinite(distance_error): raise ValueError('Nonfinite distance: '+str(key))
        hits+=1;position_errors.append(float(np.linalg.norm(error)));distance_errors.append(distance_error)
        row={'frame_id':key[0],'object_id':key[1],'detected':True,
             'true_distance_m':gt['distance_m'],'position_error_m':position_errors[-1],
             'distance_error_m':distance_error}
        covariance=prediction.get('covariance_m2')
        if covariance is not None:
            covariance=np.asarray(covariance,dtype=float)
            if covariance.shape!=(3,3) or not np.isfinite(covariance).all() or not np.allclose(covariance,covariance.T):
                raise ValueError('Symmetric finite 3x3 covariance required')
            np.linalg.cholesky(covariance)
            value=float(error @ np.linalg.solve(covariance,error))
            nees.append(value);row['nees_3d']=value
        variance=prediction.get('distance_variance_m2')
        if variance is not None:
            if not np.isfinite(variance) or variance<=0: raise ValueError('Positive distance variance required')
            covered=abs(distance_error)<=1.959963984540054*np.sqrt(variance)
            coverage.append(bool(covered));row['distance_95pct_covered']=bool(covered)
        rows.append(row)
    return {'eligible_observations':len(eligible),'detections':hits,'missed_detections':len(eligible)-hits,
            'detection_rate':hits/len(eligible) if eligible else None,
            'unmatched_valid_predictions':sum(p['valid'] for k,p in predictions.items() if k not in truth),
            'position_error_m':summarize(position_errors),'distance_error_m':summarize(distance_errors),
            'mean_nees_3d':float(np.mean(nees)) if nees else None,
            'distance_gaussian_95pct_coverage':float(np.mean(coverage)) if coverage else None,
            'coverage_sample_count':len(coverage),'per_observation':rows}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--truth',required=True)
    parser.add_argument('--predictions',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    result=evaluate(indexed(args.truth),indexed(args.predictions))
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!='per_observation'},indent=2))
