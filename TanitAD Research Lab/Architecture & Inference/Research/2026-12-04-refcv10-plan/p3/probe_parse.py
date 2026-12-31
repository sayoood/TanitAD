import sys, json, importlib.util, os
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
spec=importlib.util.spec_from_file_location('T','scripts/refc_v3_train.py'); T=importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
a=json.load(open('ops/runs.d/nt-a1x-cont-s0.argv.json'))['argv']
for extra in ([], ['--wp-index','on']):
    args=T.build_parser().parse_args(a+extra)
    print(extra, 'wp_index=',args.wp_index, 'agents=',args.agents, 'r9_plan_box_tokens=',getattr(args,'r9_plan_box_tokens',None))
    # preflight guards
    for name in ('check_effective_weights',):
        try:
            args._ew_parser=T.build_parser(); args._ew_argv=a+extra
            getattr(T,name)(args); print(name,'OK')
        except SystemExit as e: print(name,'REFUSED',str(e)[:400])
