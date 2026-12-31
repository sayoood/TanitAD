import sys,re,importlib.util
sys.path.insert(0,'.')
import test_famext as T
src=(T.CODE/'famext.py').read_text(encoding='utf-8').split('\n')
print(len(T.controls(T.FX)),'controls')
for i,ln in enumerate(src):
    m=re.search(r'# EMIT (\w+)',ln)
    if m and ln.lstrip().startswith(('row[','v =','a =')):
        mu=src[:]; mu[i]=re.match(r'\s*',ln).group(0)+'pass'
        mod=importlib.util.module_from_spec(importlib.util.spec_from_loader('m',loader=None))
        try:
            exec(compile('\n'.join(mu),'x','exec'),mod.__dict__); r=T.controls(mod); print(m.group(1),'RED:',[k for k,v in r.items() if not v][:4])
        except Exception as e: print(m.group(1),'RAISED',type(e).__name__)
