class _S:
    def __init__(self,*a,**k): pass
    def __call__(self,x,*a,**k): return x
ToTensor=Normalize=Compose=Resize=_S
