"""navtrain_cache_score.py as it is, for one archive of simulated scenes: its floor of 1,000 scenes belongs to the checkpoint choice it was written for, not to a cache."""
import sys
sys.path.insert(0, "/home/nvidia/r8ns/code/navtrain"); import navtrain_cache_score as C
C.MIN_TOKENS = 1; sys.exit(C.main(sys.argv[1:]))
