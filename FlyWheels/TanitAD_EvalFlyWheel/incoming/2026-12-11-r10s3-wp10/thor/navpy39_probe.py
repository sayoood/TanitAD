import sys
import tanitad.refs.refcv10_str as S
from navsim.common.dataclasses import SceneFilter, SensorConfig
from navsim.common.dataloader import SceneLoader
import navsim, tanitad
print("ZZPROBE_OK", sys.version.split()[0], S.K_FUT, navsim.__file__, tanitad.__file__)
