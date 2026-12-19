import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ed
ed.sub("F:/TanitAD-scratch/rollhist/deepbank/next_recov/bsmr/build/tail_tests.txt", 'marks = ["dvhat_{arm}", "codecarry_read", "headfit_{arm}",', 'marks = ["dvhat_{arm}", \'run("codecarry_read"\', "headfit_{arm}",')
print("ok")
