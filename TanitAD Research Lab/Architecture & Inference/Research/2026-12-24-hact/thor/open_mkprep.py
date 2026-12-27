"""sim_prep.sh -> open_prep.sh: the four parts of the scoring caches are joined recording by recording (a recorded recording can lie in several parts and is not named like a simulated scene)."""
import sys
s = open(sys.argv[1]).read(); a = 'do mv $O/exp.$i/metric_cache_sim.$i/*-*-* $O/exp/metric_cache_sim/ && rm -rf "${O:?}/exp.$i"; done'; assert s.count(a) == 1
s = s.replace(a, 'do (cd $O/exp.$i/metric_cache_sim.$i && for g in */; do g=${g%/}; [ "$g" = metadata ] && continue; mkdir -p $O/exp/metric_cache_sim/$g && cp -al "$g/." $O/exp/metric_cache_sim/$g/ || exit 1; done) && rm -rf "${O:?}/exp.$i"; done')
s = s.replace("# sim_prep.sh NAME WORK [LIMIT]: one cut SimScale archive", "# open_prep.sh NAME WORK (sim_prep.sh with another joining of the caches, made by mkprep.py): one cut archive"); open(sys.argv[2], "w", newline="\n").write(s)
