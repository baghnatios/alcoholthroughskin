"""Command-line reproducibility interface; no absolute data paths required."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser(description='Layered ethanol diffusion research pipeline')
    sub=p.add_subparsers(dest='command',required=True)
    d=sub.add_parser('download');d.add_argument('--destination',default='data/raw/tac_bac_merged.csv')
    d=sub.add_parser('prepare');d.add_argument('--raw',required=True);d.add_argument('--out',default='data/processed');d.add_argument('--context-hours',type=float,default=2)
    for name in ['verify','forward','sensitivity','synthetic']:
        d=sub.add_parser(name);d.add_argument('--out',default='results/'+name)
    for name in ['pilot','tune','evaluate','diagnostics']:
        d=sub.add_parser(name);d.add_argument('--data',required=True);d.add_argument('--out',default='results/'+('empirical' if name=='pilot' else 'model_v3'))
    for name in ['features','forward-diagnostic']:
        d=sub.add_parser(name);d.add_argument('--data',required=True);d.add_argument('--out',required=True)
    for name in ['nested','combined']:
        d=sub.add_parser(name);d.add_argument('--features',required=True);d.add_argument('--out',required=True)
    d=sub.add_parser('boosted');d.add_argument('--features',required=True);d.add_argument('--previous',required=True);d.add_argument('--out',required=True)
    d=sub.add_parser('result-figures');d.add_argument('--results',required=True)
    d=sub.add_parser('prepare-field');d.add_argument('--raw',required=True);d.add_argument('--out',required=True)
    d=sub.add_parser('field-challenge');d.add_argument('--data',required=True);d.add_argument('--lab-features',required=True);d.add_argument('--nested',required=True);d.add_argument('--out',required=True)
    d=sub.add_parser('assemble');d.add_argument('--lab-features',required=True);d.add_argument('--field-data',required=True);d.add_argument('--field-results',required=True);d.add_argument('--out',required=True)
    for name in ['personalization','uncertainty']:
        d=sub.add_parser(name);d.add_argument('--features',required=True);d.add_argument('--nested',required=True);d.add_argument('--out',required=True)
        if name=='personalization':d.add_argument('--data',required=True)
    d=sub.add_parser('estimate');d.add_argument('--input',required=True);d.add_argument('--model',required=True);d.add_argument('--out',required=True)
    d=sub.add_parser('reconstruct');d.add_argument('--input',required=True,help='CSV: time_s,sensor_output; NaNs allowed for missing output')
    d.add_argument('--model',default='results/model_v3/frozen_candidate.json');d.add_argument('--out',default='results/new_reconstruction.csv')
    args=p.parse_args()
    if args.command=='result-figures':
        from .result_figures import run
        print(json.dumps(run(args.results),indent=2));return
    if args.command=='boosted':
        from .boosted_evaluation import run
        print(json.dumps(run(args.features,args.previous,args.out),indent=2));return
    if args.command=='estimate':
        from .inference import run
        run(args.input,args.model,args.out);return
    if args.command in ['features','forward-diagnostic']:
        if args.command=='features':
            from .features import build_table
            result=build_table(args.data,args.out);print('Saved',len(result),'observations')
        else:
            from .forward_diagnostic import run
            print(json.dumps(run(args.data,args.out),indent=2))
        return
    if args.command in ['nested','combined']:
        if args.command=='nested':from .nested_evaluation import run
        else:from .cross_context import run
        print(json.dumps(run(args.features,args.out),indent=2));return
    if args.command=='prepare-field':
        from .field_challenge import prepare_field
        prepare_field(args.raw,args.out);return
    if args.command=='field-challenge':
        from .field_challenge import evaluate
        print(json.dumps(evaluate(args.data,args.lab_features,args.nested,args.out),indent=2));return
    if args.command=='assemble':
        from .cross_context import assemble
        result=assemble(args.lab_features,args.field_data,args.field_results,args.out);print('Saved',len(result),'observations');return
    if args.command in ['personalization','uncertainty']:
        if args.command=='personalization':
            from .personalization import run
            result=run(args.features,args.data,args.nested,args.out)
        else:
            from .uncertainty import run
            result=run(args.features,args.nested,args.out)
        print(json.dumps(result,indent=2));return
    if args.command=='download':
        from .data import download
        download(args.destination);return
    if args.command=='prepare':
        from .data import prepare
        a=prepare(args.raw,args.out,context_seconds=args.context_hours*3600)
        print(json.dumps({k:a[k] for k in ['raw_rows','participants','included_sessions','sha256']},indent=2));return
    if args.command in ['verify','forward','sensitivity','synthetic']:
        from . import experiments
        getattr(experiments,'verification' if args.command=='verify' else args.command)(args.out);return
    if args.command=='pilot':
        from .calibration import empirical
        print(json.dumps(empirical(args.data,args.out),indent=2));return
    if args.command in ['tune','evaluate']:
        from . import development
        print(json.dumps(getattr(development,args.command)(args.data,args.out),indent=2));return
    if args.command=='diagnostics':
        from .diagnostics import run
        print(json.dumps(run(args.data,args.out),indent=2));return
    if args.command=='reconstruct':
        from .development import candidate_model
        from .inverse import reconstruct
        d=pd.read_csv(args.input);c=json.loads(Path(args.model).read_text());t=d.time_s.to_numpy(float);y=d.sensor_output.to_numpy(float)
        if not np.allclose(np.diff(t),np.diff(t)[0]):raise ValueError('Input must be uniformly spaced; represent missing samples with NaN, not deleted rows')
        r=reconstruct(candidate_model(c),t,y,gain=c['effective_gain'],regularization=c['lambda'],ridge=c['ridge'],initial=True)
        out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({'time_s':t,'estimated_breath_equivalent_g_dl':r['blood'],'reforward_device_output':r['predicted'],'observed_device_output':y}).to_csv(out,index=False)
        print('Saved',out,'using an exploratory laboratory model; empirical accuracy does not transfer automatically to other devices.')

if __name__=='__main__':main()
