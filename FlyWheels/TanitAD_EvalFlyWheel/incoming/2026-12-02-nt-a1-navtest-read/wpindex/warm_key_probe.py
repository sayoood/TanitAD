from tanitad.train import refcv8_train as t
from tanitad.refs.refcv9_progress import is_refcv9_key
for k in ("decoder.layers.0.wp_index.mlp.0.weight","decoder.layers.3.wp_index.mlp.2.bias","decoder.layers.0.bev_wp.gate"):
    print(k, "is_refcv8_key=",t.is_refcv8_key(k), "is_refcv9_key=", is_refcv9_key(k))
